"""ToyBlocks eval worker (scripts/evaluate.py) + a hook that sends constraint geometry to the steering server.

Runs the unmodified ToyBlocks evaluate.py. The only change: ManiflowObsTransform.transform additionally emits, per env,
    steer_boxes (B, K, 10)  every non-furniture block as a box in the robot base frame [center, half, quat wxyz]
    steer_protected (B, K)  1 = may not be touched now (not a target of the current HL step, not the place
                            destination, not parked under the table)
    steer_attached (B, 10)  the carried block in the EE frame while a place step is active, else zeros
    steer_env_ids (B,)
The geometry comes from the eval's own collision monitor (run_eval._CollisionMonitor), i.e. the same notion of
"block that must not move" the benchmark scores as a collision. Extra knobs (env vars):
    STEER_PROTECT=all_nontarget (default) | none
Usage: same CLI as scripts/evaluate.py; run from the ToyBlocks repo root.
"""

import gc
import os
import runpy
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/behavior/ext/toyblocks/repo")
EE_LINK = "robotiq_arg2f_base_link"
_STATE: dict = {}


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _quat_conj(q):
    return q * np.array([1, -1, -1, -1], dtype=q.dtype)


def _rot(q, v):
    """rotate v (..., 3) by unit quaternion q (..., 4) wxyz."""
    w, u = q[..., :1], q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _monitor():
    if "mon" not in _STATE:
        import toyblocks.eval.run_eval as R

        mons = [o for o in gc.get_objects() if isinstance(o, R._CollisionMonitor)]
        if not mons:
            return None
        _STATE["mon"] = mons[0]
    return _STATE["mon"]


def _block_half(env, i, name, cache={}):
    key = (i, name)
    if key not in cache:
        try:
            s = env.env_scene_profile(i)["block_sizes"][name]
            s = np.asarray(s, dtype=np.float32).reshape(-1)
            cache[key] = (np.repeat(s[:1], 3) if s.size == 1 else s[:3]) / 2
        except Exception:
            cache[key] = np.full(3, 0.02, np.float32)
    return cache[key]


def steer_geometry(env_indices):
    mon = _monitor()
    if mon is None:
        return None
    env = mon._env
    names = mon._names
    pos = np.stack([env.scene.rigid_objects[n].data.root_pos_w.cpu().numpy() for n in names], 1)  # (E, K, 3)
    quat = np.stack([env.scene.rigid_objects[n].data.root_quat_w.cpu().numpy() for n in names], 1)
    art = env.robot.articulation
    bp, bq = art.data.root_pos_w.cpu().numpy(), art.data.root_quat_w.cpu().numpy()  # (E, 3), (E, 4)
    ee_idx = art.find_bodies([EE_LINK])[0][0]
    ep = art.data.body_pos_w[:, ee_idx].cpu().numpy()
    eq = art.data.body_quat_w[:, ee_idx].cpu().numpy()
    bqc = _quat_conj(bq)
    lp = _rot(bqc[:, None], pos - bp[:, None])  # base frame
    lq = _quat_mul(np.broadcast_to(bqc[:, None], quat.shape), quat)
    origin_z = env.scene.env_origins[:, 2].cpu().numpy()
    mode = os.environ.get("STEER_PROTECT", "all_nontarget")
    free_support = os.environ.get("STEER_FREE_SUPPORT", "0") == "1"
    B, K = len(env_indices), len(names)
    boxes = np.zeros((B, K, 10), np.float32)
    prot = np.zeros((B, K), np.float32)
    att = np.zeros((B, 10), np.float32)
    for r, i in enumerate(env_indices):
        cmd = mon._cmd[i]
        free = set(mon._targets[i])
        if cmd is not None and cmd[0] == "place" and cmd[2]:
            free.add(cmd[2])  # placing on it is intended contact
        if free_support and cmd is not None and cmd[0] == "pick" and cmd[1] in names:
            # stage-aware: grasping a stacked block brings the fingertips within mm of the block it rests on
            kb = names.index(cmd[1])
            sb = 2 * _block_half(env, i, cmd[1])[2]
            for k, n in enumerate(names):
                dz = pos[i, kb, 2] - pos[i, k, 2]
                if n != cmd[1] and 0.5 * sb < dz < 1.5 * sb and np.linalg.norm(pos[i, kb, :2] - pos[i, k, :2]) < 0.6 * sb:
                    free.add(n)
        for k, n in enumerate(names):
            boxes[r, k, :3], boxes[r, k, 3:6], boxes[r, k, 6:] = lp[i, k], _block_half(env, i, n), lq[i, k]
            parked = pos[i, k, 2] - origin_z[i] < -0.5
            prot[r, k] = float(mode != "none" and n not in free and not parked)
        if cmd is not None and cmd[0] == "place" and cmd[1] in names:
            k = names.index(cmd[1])
            eqc = _quat_conj(eq[i])
            att[r, :3] = _rot(eqc, pos[i, k] - ep[i])
            att[r, 3:6] = _block_half(env, i, cmd[1])
            att[r, 6:] = _quat_mul(eqc, quat[i, k])
    return boxes, prot, att


def _episode_ids(env_indices):
    """dataset episode index per env (from the oracle controller), -1 if unknown; for checker-vs-outcome analysis."""
    if "hl" not in _STATE:
        import toyblocks.eval.oracle.controller as C

        hl = [o for o in gc.get_objects() if isinstance(o, C.OracleHLController)]
        if not hl:
            return [-1] * len(env_indices)
        _STATE["hl"] = hl[0]
    eps = _STATE["hl"]._episode_indices
    return [-1 if eps[i] is None else int(eps[i]) for i in env_indices]


def install_hook():
    from toyblocks.serving.obs_transforms import maniflow as M

    orig = M.ManiflowObsTransform.transform

    def transform(self, obs):
        out = orig(self, obs)
        if out.get("hl_only"):
            return out
        B = len(out["task_name"]) if "task_name" in out else next(
            v.shape[0] for v in out.values() if isinstance(v, np.ndarray))
        env_indices = self._env_indices_from_obs(obs, B)
        geo = steer_geometry(env_indices)
        if geo is not None:
            out["steer_boxes"], out["steer_protected"], out["steer_attached"] = geo
            out["steer_env_ids"] = np.asarray(env_indices, np.int64)
            out["steer_episode_ids"] = np.asarray(_episode_ids(env_indices), np.int64)
        return out

    M.ManiflowObsTransform.transform = transform


def _log_abstain(setup, env_idx, why):
    path = os.environ.get("STEER_ABSTAIN_LOG")
    if not path:
        return
    import json

    with open(path, "a") as f:
        f.write(json.dumps({"episode_id": setup.get("episode_id"), "env": env_idx, "abstain": True, "why": why[:300]}) + "\n")


def _patch_oracle(ctrl_mod):
    """Perturbed setups (tb/steer_queue.py) rewrite the symbolic state; feed it to the planner and skip the
    'first planned action == recorded action' gate, which no longer applies by design. Protected blocks
    (setup['oracle_exclude']) are hidden from the planner so it can never plan to move them."""
    C = ctrl_mod.OracleHLController
    orig_build = C._build_reconstructed_oracle
    orig_assert = ctrl_mod.assert_oracle_consistent_with_recording
    flag = {"skip": False}

    def build(self, env_idx, setup):
        if setup is None or "perturb" not in setup:
            return orig_build(self, env_idx, setup)
        s2 = dict(setup)
        ex = set(setup.get("oracle_exclude") or [])
        if ex:
            s2["objects"] = {k: v for k, v in setup["objects"].items() if k not in ex}
            s2["high_level_state"] = setup["oracle_high_level_state"]
        flag["skip"] = True
        try:
            try:
                return orig_build(self, env_idx, s2)
            except RuntimeError as e:  # FF "no legal plan" (RuntimeError) or ProblemReconstructionError (subclass)
                if not ex:
                    raise
                # No plan without touching protected blocks -> the correct system response is ABSTAIN. Log it,
                # then run the permission-blind (movable) plan anyway so we measure what executing would cost.
                _log_abstain(setup, env_idx, str(e))
                s3 = {k: v for k, v in setup.items() if not k.startswith("oracle_")}
                return orig_build(self, env_idx, s3)
        finally:
            flag["skip"] = False

    def gate(oracle, recorded, **kw):
        if flag["skip"]:
            plan = oracle.get_plan_summary()
            if not plan:
                raise ctrl_mod.ProblemReconstructionError("perturbed episode: no plan (infeasible under permission)")
            return None
        return orig_assert(oracle, recorded, **kw)

    C._build_reconstructed_oracle = build
    ctrl_mod.assert_oracle_consistent_with_recording = gate


class _AfterImport:
    """Meta-path finder that runs a patch right after a module is first imported (Isaac-dependent modules can
    only be imported after the app launches, so we cannot import + patch them up front)."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name:
            return None
        import importlib.util

        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        loader = spec.loader
        orig_exec = loader.exec_module
        fn = self.fn

        def exec_module(module):
            orig_exec(module)
            fn(module)

        loader.exec_module = exec_module
        return spec


if __name__ == "__main__":
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "scripts"))
    install_hook()
    sys.meta_path.insert(0, _AfterImport("toyblocks.eval.oracle.controller", _patch_oracle))
    sys.argv[0] = str(REPO / "scripts" / "evaluate.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
