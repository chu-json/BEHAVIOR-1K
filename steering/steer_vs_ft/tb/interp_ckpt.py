"""Weight interpolation between the frozen policy and a fine-tuned checkpoint: theta = (1-a)*frozen + a*tuned.
  interp_ckpt.py TUNED.safetensors PREFIX A [A ...]   -> runs_ft/PREFIX_aXX/checkpoints/steps_16000_model.safetensors"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TB = Path("/home/behavior/ext/toyblocks")
BASE = TB / "models/maniflow-tb/checkpoints/steps_200000_model.safetensors"
tuned, prefix, alphas = Path(sys.argv[1]), sys.argv[2], [float(x) for x in sys.argv[3:]]
f, t = load_file(BASE), load_file(tuned)
# fixed ImageNet constants: float32 in our fine-tunes, bfloat16 in the release. Not weights; keep the fine-tune's copy.
CONST = {"policy.obs_encoder.img_mean", "policy.obs_encoder.img_std"}
assert f.keys() == t.keys() and all(f[k].shape == t[k].shape for k in f), "checkpoints differ in layout"
assert all(f[k].dtype == t[k].dtype for k in f.keys() - CONST), "checkpoints differ in dtype"
assert all(torch.allclose(f[k].float(), t[k].float(), rtol=1e-2) for k in CONST), "image constants differ"
fl = [k for k in f if f[k].is_floating_point() and k not in CONST]
assert all(torch.equal(f[k], t[k]) for k in f.keys() - set(fl) - CONST), "integer buffers differ"
num = sum(((t[k].float() - f[k].float()) ** 2).sum().item() for k in fl) ** 0.5
den = sum((f[k].float() ** 2).sum().item() for k in fl) ** 0.5
print(f"{len(f)} tensors, dtypes {({str(v.dtype) for v in f.values()})}, relative change of the fine-tune {num / den:.4f}")
with safe_open(BASE, "pt") as h:
    meta = h.metadata()
for a in alphas:
    d = TB / "runs_ft" / f"{prefix}_a{round(100 * a):02d}"
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    out = {k: torch.lerp(f[k].float(), t[k].float(), a).to(f[k].dtype) if k in set(fl) else t[k] for k in f}
    assert all(torch.isfinite(out[k]).all() for k in fl)
    save_file(out, d / "checkpoints/steps_16000_model.safetensors", metadata=meta)
    for n in ("config.yaml", "stats.json"):
        shutil.copy(tuned.parents[1] / n, d / n)
    print("wrote", d)
