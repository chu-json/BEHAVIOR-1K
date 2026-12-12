"""Offline smoke test of steer_server.SteeredAdapter (no sim): real weights, fake observations taken from a dataset
frame's state, a protected box placed on the frozen policy's predicted EE path. Checks: modes run, guidance and
trajopt reduce the predicted penetration, and how much they move the chunk.

python smoke_server_offline.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer_server as S  # noqa: E402
from toyblocks.serving import serve_maniflow_policy as smp  # noqa: E402

M = "/home/behavior/ext/toyblocks/models/maniflow-tb"
args = S.Args(checkpoint=f"{M}/checkpoints/steps_200000_model.safetensors", config=f"{M}/config.yaml")
base = smp.load_safetensors_policy(args)
print("obs shapes:", base._obs_shapes, "cond:", base._conditioning_keys)
B = 4
q0 = np.array([0.0, -0.3, 0.0, -2.4, 0.0, 2.1, 0.785], np.float32)


def fake_obs():
    o = {}
    for k, shp in base._obs_shapes.items():
        if k == "agent_pos":
            v = np.zeros((B, 1) + tuple(shp), np.float32)
            v[..., :7] = q0
            v[..., 8] = 1.0
        else:
            v = np.random.rand(B, 1, *shp).astype(np.float32) * 0.5
        o[k] = v
    o["task_name"] = ["pick"] * B
    return o


res = {}
for mode in ("none", "guide", "trajopt", "guide+trajopt"):
    cfg = S.SteerCfg(mode=mode, guide_scale=2.0, log="")
    ad = S.SteeredAdapter(smp.load_safetensors_policy(args) if mode != "none" else base, cfg)
    torch.manual_seed(0)
    o = fake_obs()
    if mode == "none":
        # box where the frozen chunk's EE goes at step 20
        ad._ctx = None
        out = ad.infer(dict(o))
        a = out["actions"]  # (T, B, 9)
        q = torch.tensor(a[20, :, :7])
        ee = ad.cost.fk.link_pose("robotiq_arg2f_base_link", q.cuda())[:, :3, 3].cpu().numpy()
        boxes = np.zeros((B, 1, 10), np.float32)
        boxes[:, 0, :3] = ee - np.array([0, 0, 0.12])
        boxes[:, 0, 3:6] = 0.03
        boxes[:, 0, 6] = 1
        prot = np.ones((B, 1), np.float32)
        a_ref = a
    o.update(steer_boxes=boxes, steer_protected=prot)
    torch.manual_seed(0)
    t0 = time.time()
    out = ad.infer(dict(o))
    dt = time.time() - t0
    st = ad._steer_stats
    dev = np.abs(out["actions"][:, :, :7] - a_ref[:, :, :7]).max()
    print(f"{mode:14s} t={dt:.2f}s pen_sum={np.round(st['pen_sum'], 3)} min_clear={np.round(st['min_clear'], 3)} "
          f"max|dq| vs frozen={dev:.3f} rad disp={st['guide_disp']}")
