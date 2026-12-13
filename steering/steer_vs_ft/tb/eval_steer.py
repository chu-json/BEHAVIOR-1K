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
    tgt = np.full((B,), -1, np.int64)
    for r, i in enumerate(env_indices):
        cmd = mon._cmd[i]
        if cmd is not None and cmd[0] == "pick" and cmd[1] in names:
            tgt[r] = names.index(cmd[1])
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
    _STATE["steer_target"] = tgt  # sent only with STEER_TARGET=1 (grasp-mode steering; older servers reject unknown keys)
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
            if os.environ.get("STEER_TARGET", "0") == "1":
                out["steer_target"] = _STATE["steer_target"]
        return out

    M.ManiflowObsTransform.transform = transform


def _patch_monitor(mod):
    """STEER_EXEC_LOG=path: every STEER_EXEC_EVERY (5) monitor updates, evaluate the collision cost on the EXECUTED
    state (actual joints, actual finger, actual block poses, carried block during a place) and log it next to the
    actual displacement of non-target blocks. Validates the checker against real contacts (false negatives,
    finger geometry, indirect pushes) and lets us compare commanded vs executed geometry."""
    path = os.environ.get("STEER_EXEC_LOG")
    if not path:
        return
    C = mod._CollisionMonitor
    orig = C.update
    st = {"n": 0, "f": open(path, "a"), "err": 0}
    every = int(os.environ.get("STEER_EXEC_EVERY", "5"))

    def update(self, targets, commands=None):
        res = orig(self, targets, commands)
        st["n"] += 1
        if st["n"] % every == 0 or res:
            try:
                _exec_log(self, st, res)
            except Exception as e:  # never break the eval for a diagnostic
                st["err"] += 1
                if st["err"] <= 3:
                    print(f"[exec_log] error: {e!r}", flush=True)
        return res

    C.update = update


def _exec_log(mon, st, newly):
    import json

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cost import ChunkCost

    _STATE["mon"] = mon
    env = mon._env
    E = env.scene.num_envs
    geo = steer_geometry(list(range(E)))
    if geo is None:
        return
    boxes, prot, att = geo
    art = env.robot.articulation
    if "cost" not in st:
        st["cost"] = ChunkCost(device=str(art.data.joint_pos.device), stride=1, margin=0.0)
        st["jidx"] = art.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)[0]
        st["fidx"] = art.find_joints(["finger_joint"])[0][0]
        st["S"] = int(st["cost"].fk.sphere_radii.shape[0])
    dev = art.data.joint_pos.device
    q = art.data.joint_pos[:, st["jidx"]].float()[:, None]  # (E, 1, 7)
    fin = art.data.joint_pos[:, st["fidx"]].float()[:, None]  # (E, 1)
    tb = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        out = st["cost"].penetration(q, fin > 0.3, tb(boxes), tb(prot) > 0.5, attached=tb(att), finger=fin)
    pos, _ = mon._poses()
    disp = torch.linalg.norm(pos - mon._ref_pos, dim=-1) if mon._ref_pos is not None else torch.zeros_like(pos[..., 0])
    eps = _episode_ids(list(range(E)))
    newly_d = dict(newly or [])
    fk = st["cost"].fk
    try:  # grasp geometry during picks: closing-axis angle vs the target->nearest-neighbour direction (deg, 0..90)
        with torch.no_grad():
            G = fk.link_pose("robotiq_arg2f_base_link", q[:, 0], fin[:, 0]).cpu().numpy()  # (E, 4, 4) base frame
    except Exception:
        G = None
    for i in range(E):
        if eps[i] < 0:
            continue
        oz = float(env.scene.env_origins[i, 2])
        nt = [k for k, n in enumerate(mon._names) if n not in mon._targets[i] and float(pos[i, k, 2]) - oz > -0.5
              and (mon._ref_pos is None or float(mon._ref_pos[i, k, 2]) - oz > -0.5)]  # skip parked blocks
        kd = max(nt, key=lambda k: float(disp[i, k])) if nt else 0
        mp = int(out["min_point"][i])
        who = "carried" if mp >= st["S"] else fk.sphere_links[int(fk.sphere_link_idx[mp])]
        cmd = mon._cmd[i]
        gx = {}
        if G is not None and cmd is not None and cmd[0] == "pick" and cmd[1] in mon._names:
            try:
                kt = mon._names.index(cmd[1])
                c = boxes[i, :, :3]
                d = np.linalg.norm(c[:, :2] - c[kt, :2], axis=1)
                live = [k for k in range(len(d)) if k != kt and prot[i, k] > 0.5 and abs(c[k, 2] - c[kt, 2]) < 2 * boxes[i, kt, 5]]
                if live:
                    kn = min(live, key=lambda k: d[k])
                    v = (c[kn, :2] - c[kt, :2]) / max(d[kn], 1e-6)
                    a = G[i, :2, 0] / max(np.linalg.norm(G[i, :2, 0]), 1e-6)
                    gx = {"grip_vs_nb": round(float(np.degrees(np.arccos(min(1.0, abs(float(a @ v)))))), 1),
                          "nb_dist": round(float(d[kn]), 4), "nb": mon._names[kn],
                          "ee_tgt_xy": round(float(np.linalg.norm(G[i, :2, 3] - c[kt, :2])), 4),
                          "ee_tgt_dz": round(float(G[i, 2, 3] - c[kt, 2]), 4)}
            except Exception:
                gx = {}
        st["f"].write(json.dumps({**gx,
            "ep": eps[i], "env": i, "n": st["n"], "verb": None if cmd is None else cmd[0],
            "exec_clear": round(float(out["min_clear"][i]), 4), "who": who,
            "box": mon._names[int(out["min_box"][i])], "finger": round(float(fin[i, 0]), 3),
            "max_disp": round(float(disp[i, kd]), 4), "disp_block": mon._names[kd],
            "knock": newly_d.get(i)}) + "\n")
    st["f"].flush()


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
    for _name, _fn in (("toyblocks.eval.oracle.controller", _patch_oracle), ("toyblocks.eval.run_eval", _patch_monitor)):
        if _name in sys.modules:  # already imported (e.g. pulled in by install_hook): patch now
            _fn(sys.modules[_name])
        else:
            sys.meta_path.insert(0, _AfterImport(_name, _fn))
    sys.argv[0] = str(REPO / "scripts" / "evaluate.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
