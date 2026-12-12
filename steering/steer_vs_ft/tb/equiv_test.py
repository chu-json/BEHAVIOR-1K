"""Exact equivalence: official ManiFlowInferAdapter vs SteeredAdapter(mode=none) with steer keys present, same seed/obs."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer_server as S  # noqa: E402
from toyblocks.serving import serve_maniflow_policy as smp  # noqa: E402
M = "/home/behavior/ext/toyblocks/models/maniflow-tb"
args = S.Args(checkpoint=f"{M}/checkpoints/steps_200000_model.safetensors", config=f"{M}/config.yaml")
base = smp.load_safetensors_policy(args)
B = 4
rng = np.random.default_rng(0)
o = {}
for k, shp in base._obs_shapes.items():
    o[k] = rng.random((B, 1, *shp)).astype(np.float32) * 0.5
o["task_name"] = ["pick 310,195"] * B
outs = []
for rep in range(2):
    torch.manual_seed(0); torch.cuda.manual_seed(0)
    outs.append(base.infer({k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in o.items()}))
print("official vs official:", {k: float(np.abs(np.asarray(outs[0][k]) - np.asarray(outs[1][k])).max())
                                for k in outs[0] if isinstance(outs[0][k], np.ndarray)})
ad = S.SteeredAdapter(base, S.SteerCfg(mode="none", log=""))
o2 = dict(o)
o2.update(steer_boxes=np.zeros((B, 3, 10), np.float32) + np.array([0.5, 0, 0.1, .02, .02, .02, 1, 0, 0, 0], np.float32),
          steer_protected=np.ones((B, 3), np.float32), steer_attached=np.zeros((B, 10), np.float32),
          steer_env_ids=np.arange(B))
torch.manual_seed(0); torch.cuda.manual_seed(0)
st = ad.infer(o2)
print("keys official:", sorted(outs[0]), "steered:", sorted(st))
for k in outs[0]:
    if isinstance(outs[0][k], np.ndarray):
        print(k, np.asarray(outs[0][k]).shape, np.asarray(st[k]).shape, "max|diff|", float(np.abs(np.asarray(outs[0][k]) - np.asarray(st[k])).max()))
    else:
        print(k, "official", outs[0][k] if not isinstance(outs[0][k], (list, dict)) or len(str(outs[0][k])) < 200 else "...", "steered", st.get(k) if len(str(st.get(k))) < 200 else "...")
