"""Batched, differentiable forward kinematics for the ToyBlocks FR3 + Robotiq 2F-85 (torch, no kinematics library).

Parses the cuRobo kinematics URDF and collision-sphere file that ToyBlocks vendors for its planner, so the swept
volume we check is the same one the expert planner avoids collisions with. Frame: URDF `base_link` (= robot base;
validated against the dataset's `observation.state.ee_position` in fk_check.py).

Usage:
    fk = FR3FK(device="cuda")
    centers, radii = fk.spheres(q7, finger)   # q7 (..., 7) rad, finger (...) finger_joint rad (0 = open)
    ee = fk.link_pose("robotiq_arg2f_base_link", q7)  # (..., 4, 4)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import yaml

CFG = Path("/home/behavior/ext/toyblocks/repo/src/toyblocks/vecgen/planner/configs/robot")
URDF = CFG / "fr3_model_full_robotiq_2f85_kinematics.urdf"
SPHERES = CFG / "fr3_model_full_robotiq_2f85_collision_spheres.yml"
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]


def _rpy(r: float, p: float, y: float) -> torch.Tensor:
    r, p, y = (torch.tensor(v, dtype=torch.float64) for v in (r, p, y))
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack(
        [
            torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr]),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr]),
            torch.stack([-sp, cp * sr, cp * cr]),
        ]
    )


def _axis_angle(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) about a fixed unit axis by angles q (...)."""
    a = axis / axis.norm()
    K = torch.zeros(3, 3, dtype=q.dtype, device=q.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
    s, c = q.sin()[..., None, None], q.cos()[..., None, None]
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    return eye + s * K + (1 - c) * (K @ K)


class FR3FK:
    def __init__(self, device: str = "cpu", dtype: torch.dtype = torch.float32):
        self.device, self.dtype = device, dtype
        root = ET.parse(URDF).getroot()
        self.joints: dict[str, dict] = {}
        self.child_joint: dict[str, str] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
            T = torch.eye(4, dtype=torch.float64)
            T[:3, :3], T[:3, 3] = _rpy(*rpy), torch.tensor(xyz, dtype=torch.float64)
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
            mim = j.find("mimic")
            self.joints[j.get("name")] = {
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "T": T.to(device, dtype),
                "axis": torch.tensor(axis, device=device, dtype=dtype),
                "mimic": None if mim is None else (mim.get("joint"), float(mim.get("multiplier", 1)),
                                                   float(mim.get("offset", 0))),
            }
            self.child_joint[j.find("child").get("link")] = j.get("name")
        sph = yaml.safe_load(open(SPHERES))["collision_spheres"]
        self.sphere_links = list(sph.keys())
        self.sphere_link_idx, centers, radii = [], [], []
        for li, link in enumerate(self.sphere_links):
            for s in sph[link]:
                self.sphere_link_idx.append(li)
                centers.append(s["center"])
                radii.append(s["radius"])
        self.sphere_link_idx = torch.tensor(self.sphere_link_idx, device=device)
        self.sphere_centers = torch.tensor(centers, device=device, dtype=dtype)  # (S, 3) in link frame
        self.sphere_radii = torch.tensor(radii, device=device, dtype=dtype)  # (S,)
        # Which spheres belong to the gripper (for "hand only" checks).
        self.gripper_sphere = torch.tensor(
            [not self.sphere_links[i].startswith("panda_link") for i in self.sphere_link_idx.tolist()],
            device=device,
        )

    def chain(self, tip: str) -> list[str]:
        names, link = [], tip
        while link in self.child_joint:
            jn = self.child_joint[link]
            names.append(jn)
            link = self.joints[jn]["parent"]
        return names[::-1]

    def _joint_value(self, name: str, q7: torch.Tensor, finger: torch.Tensor | None) -> torch.Tensor | None:
        j = self.joints[name]
        if j["mimic"] is not None:
            src, mult, off = j["mimic"]
            v = self._joint_value(src, q7, finger)
            return None if v is None else v * mult + off
        if name in ARM_JOINTS:
            return q7[..., ARM_JOINTS.index(name)]
        if name == "finger_joint":
            return finger if finger is not None else torch.zeros_like(q7[..., 0])
        return None

    def link_poses(self, links: list[str], q7: torch.Tensor, finger: torch.Tensor | None = None) -> dict:
        """4x4 poses (..., 4, 4) of the requested links, sharing work along common chain prefixes."""
        q7 = q7.to(self.device, self.dtype)
        batch = q7.shape[:-1]
        cache: dict[str, torch.Tensor] = {}
        eye = torch.eye(4, device=self.device, dtype=self.dtype).expand(*batch, 4, 4)

        def pose(link: str) -> torch.Tensor:
            if link in cache:
                return cache[link]
            if link not in self.child_joint:
                cache[link] = eye
                return eye
            jn = self.child_joint[link]
            j = self.joints[jn]
            T = pose(j["parent"]) @ j["T"]
            v = self._joint_value(jn, q7, finger)
            if j["type"] in ("revolute", "continuous") and v is not None:
                R = torch.zeros(*batch, 4, 4, device=self.device, dtype=self.dtype)
                R[..., :3, :3] = _axis_angle(j["axis"], v)
                R[..., 3, 3] = 1
                T = T @ R
            cache[link] = T
            return T

        return {lk: pose(lk) for lk in links}

    def link_pose(self, link: str, q7: torch.Tensor, finger: torch.Tensor | None = None) -> torch.Tensor:
        return self.link_poses([link], q7, finger)[link]

    def spheres(self, q7: torch.Tensor, finger: torch.Tensor | None = None):
        """World (base-frame) sphere centers (..., S, 3) and radii (S,)."""
        P = self.link_poses(self.sphere_links, q7, finger)
        stack = torch.stack([P[lk] for lk in self.sphere_links], dim=-3)  # (..., L, 4, 4)
        T = stack[..., self.sphere_link_idx, :, :]  # (..., S, 4, 4)
        c = (T[..., :3, :3] @ self.sphere_centers[..., None])[..., 0] + T[..., :3, 3]
        return c, self.sphere_radii
