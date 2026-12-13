"""ManiFlow-TB policy server with inference-time constraint steering (no weight updates).

Drop-in replacement for `python -m toyblocks.serving.serve_maniflow_policy` (same CLI + steering flags). The eval
client (tb/eval_steer.py) adds per-env keys to each request:
    steer_boxes      (B, K, 10) float32  block boxes in the robot base frame [center, half extents, quat wxyz]
    steer_protected  (B, K)     float32  1 = must not be touched now
    steer_attached   (B, 10)    float32  carried block box in the EE (robotiq base) frame, or zeros  [optional]
Steering modes (--steer.mode):
    none     frozen policy (still logs predicted clearance of what it executes: the checker's view)
    guide    cost-gradient guidance inside the Euler flow loop (VLS-style, on the clean-action estimate)
    trajopt  post-hoc chunk optimization: min penetration + w_dev * ||q - q_pi||^2 + w_smooth * ||dq||^2
    guide+trajopt
Per-inference logs (jsonl): predicted min clearance before/after steering, cost, guidance displacement.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost import ChunkCost  # noqa: E402
from toyblocks.serving import serve_maniflow_policy as smp  # noqa: E402
from toyblocks.serving.policy_server import PolicyServer  # noqa: E402

STEER_KEYS = ("steer_boxes", "steer_protected", "steer_attached", "steer_env_ids", "steer_episode_ids", "steer_target")


@dataclasses.dataclass
class SteerCfg:
    mode: str = "none"  # none | guide | trajopt | guide+trajopt | probe | bon | adaptive | adaptive+trajopt
    n_samples: int = 8  # probe / bon: samples drawn per call (bon = best-of-N SELECTION baseline, not steering)
    risk_thresh: float = 0.0  # adaptive: guide only envs whose unguided chunk has min_clear < this (m)
    escalate_calls: int = 0  # adaptive: after a risky call, keep guiding that episode for this many further calls
    mode_w: float = 0.0  # adaptive: >0 adds a grasp-MODE term (needs steer_target): when the pick target has a
    #   protected neighbour within mode_gap (edge gap, m) at its height and the predicted grasp closes toward it
    #   (angle < mode_ang deg), gate guidance on and push the closing axis toward parallel to the neighbour face
    mode_gap: float = 0.03
    mode_ang: float = 45.0
    guide_scale: float = 1.0  # step size on the normalized action per unit (clipped) gradient
    guide_from_step: int = 0  # first Euler step (0..N-1) where guidance is applied
    guide_clip: float = 0.05  # max |delta| per element per Euler step (normalized units)
    margin: float = 0.01  # m, clearance demanded from protected boxes
    horizon: int = 50  # chunk steps the cost covers (25 executed, 50 predicted)
    stride: int = 2
    trajopt_iters: int = 30
    trajopt_lr: float = 0.01  # rad
    w_dev: float = 1.0
    w_smooth: float = 10.0
    log: str = ""  # jsonl path for per-inference steering stats


@dataclasses.dataclass
class Args(smp.Args):
    steer: SteerCfg = dataclasses.field(default_factory=SteerCfg)


class SteeredAdapter(smp.ManiFlowInferAdapter):
    def __init__(self, base: smp.ManiFlowInferAdapter, cfg: SteerCfg):
        self.__dict__.update(base.__dict__)
        self.cfg = cfg
        self.cost = ChunkCost(device="cuda", stride=cfg.stride, margin=cfg.margin)
        dev = "cuda"
        self._amin = torch.tensor(self.actions_min, device=dev)
        self._aden = torch.tensor(self.actions_denominator, device=dev)
        self._ctx: dict | None = None
        self._log = open(cfg.log, "a") if cfg.log else None
        self._ncall = 0
        self._guide_mask = None  # (B,) bool: which envs get guidance in the current sampler pass
        self._use_mode = False
        self._force_x0 = None  # reuse this initial noise (adaptive re-sampling from the same x0)
        self._last_x0 = None
        self._ep_ids: list = []
        self._escalate: dict = {}  # episode id -> remaining forced-guidance calls (adaptive escalation)
        pol = self._policy
        self._orig_predict = pol.predict_action
        pol.predict_action = self._predict_action  # instance patch; class untouched
        pol.sample_ode = self._sample_ode_guided

    # ---------- helpers ----------
    def _denorm_arm(self, x: torch.Tensor) -> torch.Tensor:
        """normalized (..., 9) -> absolute joint targets (..., 7) (differentiable; clip as in serving)."""
        q = (x[..., :7].float() + 1.0) / 2 * self._aden + self._amin
        return torch.minimum(torch.maximum(q, self._amin), self._amin + self._aden)

    def _chunk_cost(self, x: torch.Tensor, ctx: dict | None = None) -> tuple[torch.Tensor, dict]:
        c = ctx or self._ctx
        h = self.cfg.horizon
        q = self._denorm_arm(x[:, :h])
        grip = x[:, :h, 7].float() > 0.5
        out = self.cost.penetration(q, grip, c["boxes"], c["protected"], attached=c.get("attached"))
        return out["pen_sum"], out

    def _mode_cost(self, x: torch.Tensor, ctx: dict | None = None):
        """Grasp-mode term. Returns cost (B,), grasp angle at the closest approach (deg, 0 = closing toward the
        neighbour, 90 = parallel to its face), active (B,) = target with a near neighbour, approach (B,) = the chunk
        comes within 5 cm (xy) of the target."""
        c = ctx or self._ctx
        B, dev = x.shape[0], x.device
        zero = torch.zeros(B, device=dev)
        if c is None or "target" not in c:
            return zero, zero + 90.0, zero.bool(), zero.bool()
        q = self._denorm_arm(x[:, : self.cfg.horizon])
        G = self.cost.fk.link_pose("robotiq_arg2f_base_link", q)  # (B, T, 4, 4)
        bx, prot, tgt = c["boxes"], c["protected"], c["target"]
        ti = tgt.clamp(min=0)
        ar = torch.arange(B, device=dev)
        tc, th = bx[ar, ti, :3], bx[ar, ti, 3:6]  # (B, 3)
        d = (bx[..., :2] - tc[:, None, :2]).norm(dim=-1)  # (B, K)
        live = prot & ((bx[..., 2] - tc[:, None, 2]).abs() < 2 * th[:, None, 2])
        live[ar, ti] = False
        gap = d - th[:, None, 0] - bx[..., 3]  # edge gap along the centre line (axis-aligned cube approx.)
        gap = torch.where(live, gap, torch.full_like(gap, 1e3))
        kn = gap.argmin(1)
        active = (tgt >= 0) & (gap[ar, kn] < self.cfg.mode_gap)
        v = bx[ar, kn, :2] - tc[:, :2]
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        a = G[..., :2, 0]
        a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, T, 2) closing axis in xy
        cos = (a * v[:, None]).sum(-1).abs()
        sin = (a[..., 0] * v[:, None, 1] - a[..., 1] * v[:, None, 0]).abs()
        th_ = torch.atan2(sin, cos)  # (B, T) 0..pi/2
        dxy = (G[..., :2, 3] - tc[:, None, :2]).norm(dim=-1)
        w = torch.sigmoid((0.06 - dxy) / 0.01)
        cost = (w * (torch.pi / 2 - th_) ** 2).sum(1) / w.sum(1).clamp(min=1e-3)
        cost = cost * active.float()
        ang = torch.rad2deg(th_[ar, dxy.argmin(1)])
        return cost, ang, active, dxy.min(1).values < 0.05

    # ---------- guided sampler ----------
    def _sample_ode_guided(self, x0=None, N=None, **model_kwargs):
        pol = self._policy
        N = N or pol.num_inference_steps
        dt = 1.0 / N
        if self._force_x0 is not None and self._force_x0.shape == x0.shape:
            x0 = self._force_x0
        self._last_x0 = x0.detach().clone()
        x = x0.detach().clone()
        B = x.shape[0]
        t = torch.arange(0, N, device=x0.device, dtype=x0.dtype) / N
        traj = [x.clone()]
        guide = self._ctx is not None and self._guide_mask is not None and bool(self._guide_mask.any())
        gm = self._guide_mask.view(-1, 1, 1).float() if guide else None
        disp = torch.zeros(B, device=x.device)
        for i in range(N):
            ti = torch.ones((B,), device=pol.device) * t[i]
            target_t = ti + dt if pol.sample_target_t_mode == "absolute" else dt
            with torch.no_grad():
                v = pol.model(x, ti, target_t=target_t, **model_kwargs)
            x_next = x + v * dt
            if guide and i >= self.cfg.guide_from_step:
                with torch.enable_grad(), torch.autocast("cuda", enabled=False):
                    x1 = (x + (1 - t[i]) * v).float().detach().requires_grad_(True)
                    cost, _ = self._chunk_cost(x1)
                    if self._use_mode:
                        cost = cost + self.cfg.mode_w * self._mode_cost(x1)[0]
                    (g,) = torch.autograd.grad(cost.sum(), x1)
                step = (-self.cfg.guide_scale * g).clamp(-self.cfg.guide_clip, self.cfg.guide_clip)
                step[..., 7:] = 0  # never steer gripper / play mode through geometry
                step = step * gm
                x_next = x_next + step.to(x_next.dtype)
                disp += step.float().abs().amax(dim=(1, 2))
            x = x_next.detach()
            traj.append(x.clone())
        self._guide_disp = disp
        return traj

    # ---------- post-hoc trajectory optimization ----------
    def _trajopt(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cfg.horizon
        q_pi = self._denorm_arm(x[:, :h]).detach()
        grip = x[:, :h, 7].float() > 0.5
        c = self._ctx
        q = q_pi.clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=self.cfg.trajopt_lr)
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            for _ in range(self.cfg.trajopt_iters):
                pen = self.cost.penetration(q, grip, c["boxes"], c["protected"], attached=c.get("attached"))["pen_sum"]
                dev = ((q - q_pi) ** 2).sum(dim=(1, 2))
                smooth = ((q[:, 1:] - q[:, :-1]) - (q_pi[:, 1:] - q_pi[:, :-1])).pow(2).sum(dim=(1, 2))
                loss = (100.0 * pen + self.cfg.w_dev * dev + self.cfg.w_smooth * smooth).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
        xn = x.clone().float()
        xn[:, :h, :7] = 2 * (q.detach() - self._amin) / self._aden - 1.0
        return xn.to(x.dtype)

    # ---------- predict ----------
    def _rep_ctx(self, K: int) -> dict:
        return {k: v.repeat_interleave(K, 0) for k, v in self._ctx.items()}

    @staticmethod
    def _rep_obs(obs: dict, K: int) -> dict:
        out = {}
        for k, v in obs.items():
            if torch.is_tensor(v):
                out[k] = v.repeat_interleave(K, 0)
            elif isinstance(v, (list, tuple)):
                out[k] = [x for x in v for _ in range(K)]
            else:
                out[k] = v
        return out

    def _ee_path(self, x: torch.Tensor) -> torch.Tensor:
        q = self._denorm_arm(x[:, : self.cfg.horizon])
        return self.cost.fk.link_pose("robotiq_arg2f_base_link", q)[..., :3, 3]  # (B, T, 3)

    def _predict_action(self, obs_dict):
        self._guide_disp = None
        self._use_mode = False
        mode = self.cfg.mode
        extra = {}
        if self._ctx is None:
            self._guide_mask = None
            return self._orig_predict(obs_dict)
        B = len(self._ctx["boxes"])
        dev = self._ctx["boxes"].device
        if mode in ("probe", "bon"):
            K = self.cfg.n_samples
            self._guide_mask = None
            xs = self._orig_predict(self._rep_obs(obs_dict, K))["action_pred"]  # (B*K, T, D), sample k of env b at b*K+k
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                pen, out = self._chunk_cost(xs.float(), self._rep_ctx(K))
                pen, mc = pen.view(B, K), out["min_clear"].view(B, K)
                ee = self._ee_path(xs.float()).view(B, K, -1, 3)
                spread = (ee - ee.mean(1, keepdim=True)).norm(dim=-1).mean(dim=(1, 2))  # mean EE dev from sample mean (m)
            pick = torch.zeros(B, dtype=torch.long, device=dev)  # probe: execute sample 0 = an ordinary frozen draw
            if mode == "bon":  # lowest predicted penetration; ties keep sample 0 (the policy's own draw)
                score = pen + 1e-6 * torch.arange(K, device=dev).view(1, K)
                pick = score.argmin(1)
            x = xs.view(B, K, *xs.shape[1:])[torch.arange(B, device=dev), pick]
            extra = {"frac_clear": (pen <= 0).float().mean(1).tolist(), "best_min_clear": mc.max(1).values.tolist(),
                     "k0_min_clear": mc[:, 0].tolist(), "spread_m": spread.tolist(), "picked": pick.tolist()}
        elif mode.startswith("adaptive"):
            self._guide_mask = None
            res = self._orig_predict(obs_dict)
            x = res["action_pred"]
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                pen0, out0 = self._chunk_cost(x.float())
            risky = out0["min_clear"] < self.cfg.risk_thresh
            if self.cfg.escalate_calls > 0 and len(self._ep_ids) == B:
                held = torch.tensor([self._escalate.get(e, 0) > 0 for e in self._ep_ids], device=dev)
                for e, r in zip(self._ep_ids, risky.tolist()):
                    self._escalate[e] = self.cfg.escalate_calls if r else max(0, self._escalate.get(e, 0) - 1)
                extra["held"] = (held & ~risky).tolist()
                risky = risky | held
            if self.cfg.mode_w > 0 and "target" in self._ctx:
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    _, ang0, act0, appr0 = self._mode_cost(x.float())
                bad = act0 & appr0 & (ang0 < self.cfg.mode_ang)
                extra.update({"mode_bad": bad.tolist(), "pre_ang": ang0.tolist(), "mode_active": act0.tolist()})
                risky = risky | bad
                self._use_mode = True
            extra.update({"risky": risky.tolist(), "pre_min_clear": out0["min_clear"].tolist()})
            if bool(risky.any()):  # re-sample from the SAME noise, guidance only on the risky envs
                self._force_x0, self._guide_mask = self._last_x0, risky
                x2 = self._orig_predict(obs_dict)["action_pred"]
                self._force_x0, self._guide_mask = None, None
                if self._use_mode:
                    with torch.no_grad(), torch.autocast("cuda", enabled=False):
                        extra["post_ang"] = self._mode_cost(x2.float())[1].tolist()
                x = torch.where(risky.view(-1, 1, 1), x2, x)
                if "trajopt" in mode:
                    xt = self._trajopt(x)
                    x = torch.where(risky.view(-1, 1, 1), xt, x)
        else:
            self._guide_mask = torch.ones(B, dtype=torch.bool, device=dev) if "guide" in mode else None
            x = self._orig_predict(obs_dict)["action_pred"]
            self._guide_mask = None
            if "trajopt" in mode:
                x = self._trajopt(x)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            cost, out = self._chunk_cost(x.float())
        self._steer_stats = {
            "pen_sum": cost.tolist(),
            "min_clear": out["min_clear"].tolist(),
            "guide_disp": None if self._guide_disp is None else self._guide_disp.tolist(),
            **extra,
        }
        To = self._policy.n_obs_steps
        return {"action": x[:, To - 1 : To - 1 + self._policy.n_action_steps], "action_pred": x}

    def infer(self, obs):
        self._ncall += 1
        t0 = time.time()
        if "steer_boxes" in obs:
            dev = "cuda"
            self._ctx = {
                "boxes": torch.as_tensor(np.asarray(obs["steer_boxes"]), device=dev, dtype=torch.float32),
                "protected": torch.as_tensor(np.asarray(obs["steer_protected"]), device=dev) > 0.5,
            }
            if "steer_attached" in obs:
                self._ctx["attached"] = torch.as_tensor(np.asarray(obs["steer_attached"]), device=dev,
                                                        dtype=torch.float32)
            if "steer_target" in obs:
                self._ctx["target"] = torch.as_tensor(np.asarray(obs["steer_target"]), device=dev, dtype=torch.long)
            env_ids = np.asarray(obs.get("steer_env_ids", [])).tolist()
            ep_ids = np.asarray(obs.get("steer_episode_ids", [])).tolist()
        else:
            self._ctx, env_ids, ep_ids = None, [], []
        self._ep_ids = ep_ids
        for k in STEER_KEYS:
            obs.pop(k, None)
        self._steer_stats = None
        out = super().infer(obs)
        if self._log is not None and self._steer_stats is not None:
            rec = {"call": self._ncall, "t": round(time.time() - t0, 4), "mode": self.cfg.mode, "env": env_ids, "ep": ep_ids,
                   **self._steer_stats}
            self._log.write(json.dumps(rec) + "\n")
            self._log.flush()
        return out


def main(args: Args) -> None:
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    base = smp.load_safetensors_policy(args)
    policy = SteeredAdapter(base, args.steer)
    meta = policy.metadata
    logging.info("Steer cfg: %s", args.steer)
    PolicyServer(policy=policy, host="0.0.0.0", port=args.port, metadata=meta).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
