"""Build the exact ManiFlow-TB training dataloader of an FT run (same YAML + CLI dotlist as the launcher's
dry-run command, our drop-list filter included) on CPU and inspect real decoded batches.

Reports: samples/episodes per root after every filter, batch keys/shapes/dtypes, RGB stats per camera (blank or
corrupt frames show up as near-constant images), normalised state/action ranges against the released stats,
language/skill strings, target heatmap mass, and saves a PNG grid (front | gripper | heatmap) per sample.
Usage (from repo/maniflow-tb, PYTHONPATH=<this dir>):
  ft_inspect_batches.py --cmd cmd.sh --out DIR [--batches 4]
"""
import argparse, collections, os, re, shlex, sys, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cmd", required=True, help="file with the launcher's dry-run command")
ap.add_argument("--out", required=True)
ap.add_argument("--batches", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
text = open(a.cmd).read().replace("\\\n", " ")
toks = shlex.split(text[text.index("hvla/training/train_hvla.py") + len("hvla/training/train_hvla.py"):])
cfg_yaml = toks[toks.index("--config_yaml") + 1]
rest = [t for i, t in enumerate(toks) if t != "--config_yaml" and (i == 0 or toks[i - 1] != "--config_yaml")]
from accelerate import PartialState
PartialState()
from omegaconf import OmegaConf
from hvla.training.trainer_utils.trainer_tools import normalize_dotlist_args
cfg = OmegaConf.merge(OmegaConf.load(cfg_yaml), OmegaConf.from_dotlist(normalize_dotlist_args(rest)))
cfg.datasets.vla_data.num_workers = 0
cfg.datasets.vla_data.per_device_batch_size = 8
from hvla.dataloader.franka_dataset import build_franka_multimodal_dataloader
train_loader, val_loader = build_franka_multimodal_dataloader(cfg)
ds = train_loader.dataset
rep = {"train_len": len(ds), "val_len": len(val_loader.dataset) if val_loader is not None else None}
# effective distribution: samples + episodes per root
inner = getattr(ds, "dataset", ds)
roots = collections.Counter()
eps_by_root = collections.defaultdict(set)
idx_attr = next((n for n in ("_index", "index", "_samples", "samples") if hasattr(inner, n)), None)
if hasattr(inner, "_episode_root"):
    groups = getattr(inner, "_episode_groups", {})
    for ep, tbl in groups.items():
        r = str(inner._episode_root.get(ep, inner.root))
        eps_by_root[r].add(ep)
        roots[r] += len(tbl)
rep["rows_per_root_after_filters"] = dict(roots)
rep["episodes_per_root_after_filters"] = {r: len(v) for r, v in eps_by_root.items()}
stats = json.load(open("/home/behavior/ext/toyblocks/models/maniflow-tb/stats.json"))
summ = collections.defaultdict(list)
langs = collections.Counter()
import torch
it = iter(train_loader)
for b in range(a.batches):
    batch = next(it)
    if b == 0:
        def shapes(x, p=""):
            out = {}
            if isinstance(x, dict):
                for k, v in x.items():
                    out.update(shapes(v, f"{p}{k}."))
            elif torch.is_tensor(x):
                out[p[:-1]] = (tuple(x.shape), str(x.dtype))
            elif isinstance(x, (list, tuple)) and x and isinstance(x[0], str):
                out[p[:-1]] = ("list[str]", len(x))
            return out
        rep["batch_keys"] = {k: str(v) for k, v in shapes(batch).items()}
    flat = {}
    def walk(x, p=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{p}{k}.")
        else:
            flat[p[:-1]] = x
    walk(batch)
    for k, v in flat.items():
        if torch.is_tensor(v) and v.dtype.is_floating_point:
            vv = v.float()
            summ[k].append((float(vv.min()), float(vv.max()), float(vv.mean()), float(vv.std())))
            if vv.dim() >= 4 and ("rgb" in k or "image" in k or "camera" in k or "heatmap" in k or "target" in k):
                per = vv.flatten(1).std(1)
                summ[k + "::per_sample_std_min"].append((float(per.min()),) * 4)
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
            langs.update(v)
    if b == 0:
        try:
            import cv2
            imgs = {k: v for k, v in flat.items() if torch.is_tensor(v) and v.dim() >= 4 and v.dtype.is_floating_point}
            rows = []
            for i in range(min(8, next(iter(imgs.values())).shape[0])):
                tiles = []
                for k, v in sorted(imgs.items()):
                    x = v[i]
                    while x.dim() > 3:
                        x = x[-1]
                    if x.shape[0] in (1, 3):
                        x = x.permute(1, 2, 0)
                    x = x.numpy()
                    x = (x - x.min()) / (x.max() - x.min() + 1e-8) * 255
                    x = x.astype(np.uint8)
                    if x.shape[-1] == 1:
                        x = np.repeat(x, 3, -1)
                    tiles.append(cv2.resize(np.ascontiguousarray(x[..., :3]), (320, 180)))
                rows.append(np.concatenate(tiles, 1))
            cv2.imwrite(os.path.join(a.out, "batch0_grid.png"), np.concatenate(rows, 0)[..., ::-1])
            rep["grid_columns"] = sorted(imgs)
        except Exception as e:  # noqa: BLE001
            rep["grid_error"] = repr(e)
rep["tensor_stats(min,max,mean,std) over batches"] = {k: [round(float(np.mean([t[j] for t in v])), 4) for j in range(4)]
                                                      for k, v in summ.items()}
rep["language_strings_top"] = langs.most_common(15)
json.dump(rep, open(os.path.join(a.out, "inspect.json"), "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
