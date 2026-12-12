"""Calibrate the FK sphere-vs-box checker on expert demonstrations (which cuRobo planned collision-free).

For every frame: robot spheres at the recorded joint position + finger angle; protected boxes = blocks not named in
the current high-level action's args and not parked. Reports the false-alarm rate (predicted penetration on
collision-free expert motion) per sphere group, as a function of margin.

python check_cost_on_demos.py /home/behavior/ext/toyblocks/probe/f0.parquet
"""

import json
import sys

import numpy as np
import pandas as pd
import torch

from cost import box_sdf
from fk import FR3FK

df = pd.read_parquet(sys.argv[1])
pose_cols = [c for c in df.columns if c.startswith("observation.state.object_pose.block")]
names = [c.split(".")[-1] for c in pose_cols]
fk = FR3FK(dtype=torch.float64)

rows = df.iloc[::3]
q = torch.tensor(np.stack(rows["observation.state.joint_position"].values))
finger = torch.tensor(rows["observation.state.gripper_position"].values.astype(np.float64))
centers, radii = fk.spheres(q, finger)  # (F, S, 3)
poses = np.stack([np.stack(rows[c].values) for c in pose_cols], axis=1)  # (F, K, 7) xyz + quat wxyz
half = rows["observation.state.cube_scale"].values[:, None, None] / 2 * np.ones((1, len(names), 3))
boxes = torch.tensor(np.concatenate([poses[..., :3], half, poses[..., 3:7]], axis=-1))
prot = np.ones((len(rows), len(names)), bool)
for i, a in enumerate(rows["action.high_level_args"].values):
    used = set(json.loads(a)) if a else set()
    prot[i] = [n not in used for n in names]
prot &= poses[..., 2] > -0.5  # parked blocks sit below the table
prot = torch.tensor(prot)
sdf = box_sdf(centers, boxes)  # (F, S, K)
clear = sdf - radii[None, :, None]
clear = torch.where(prot[:, None, :], clear, torch.full_like(clear, 9.0))
grip = fk.gripper_sphere
for label, sel in (("all spheres", slice(None)), ("gripper", grip), ("arm links", ~grip)):
    c = clear[:, sel].amin(dim=(1, 2))
    print(f"{label:12s} frames {len(c)}  min clear {c.min():.4f} m  p1 {c.quantile(0.01):.4f}  "
          + "  ".join(f"pen>{m*100:.0f}cm {(c < -m).float().mean():.3%}" for m in (0.0, 0.005, 0.01, 0.02)))
worst = clear.amin(dim=(1, 2)).argmin()
s, k = divmod(int(clear[worst].argmin()), clear.shape[-1])
print("worst frame", int(worst), "sphere link", fk.sphere_links[int(fk.sphere_link_idx[s])], "block", names[k],
      "clear", float(clear[worst].min()), "hl args", rows["action.high_level_args"].values[worst])
