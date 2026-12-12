"""Constraint cost for action chunks: robot collision spheres (FK) vs. protected oriented boxes (blocks/obstacles).

All torch, differentiable in the joint targets (for guidance) and batched (for best-of-N).

boxes: (B, K, 10) = [center xyz, half-extent xyz, quat wxyz] in the robot base frame.
protected: (B, K) bool — boxes the robot must not touch (others are ignored).
"""

from __future__ import annotations

import torch

from fk import FR3FK

# Robotiq 2F-85 finger_joint: 0 = open, ~0.8 rad = closed (URDF limit). Binary gripper -> two poses.
FINGER_OPEN, FINGER_CLOSED = 0.0, 0.7


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v (..., 3) by the inverse of unit quaternions q (..., 4) wxyz."""
    w, xyz = q[..., :1], q[..., 1:]
    xyz = -xyz
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def box_sdf(p: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Signed distance from points p (B, P, 3) to boxes (B, K, 10) -> (B, P, K)."""
    c, h, q = boxes[..., None, :, 0:3], boxes[..., None, :, 3:6], boxes[..., None, :, 6:10]
    local = quat_rotate_inv(q.expand(*p.shape[:-1], boxes.shape[-2], 4), p[..., :, None, :] - c)
    d = local.abs() - h
    outside = d.clamp(min=0).norm(dim=-1)
    inside = d.max(dim=-1).values.clamp(max=0)
    return outside + inside


class ChunkCost:
    def __init__(self, device="cuda", stride: int = 2, margin: float = 0.0, gripper_only: bool = False):
        self.fk = FR3FK(device=device)
        self.stride, self.margin, self.gripper_only = stride, margin, gripper_only

    def penetration(self, q: torch.Tensor, grip_closed: torch.Tensor, boxes: torch.Tensor,
                    protected: torch.Tensor, attached: torch.Tensor | None = None,
                    finger: torch.Tensor | None = None) -> dict:
        """q (B, T, 7) abs joint targets; grip_closed (B, T) bool/float; returns per-chunk costs.

        attached (B, 10): carried block box in the EE (robotiq_arg2f_base_link) frame, all-zero rows = none.
        Modelled as a 3x3x3 grid of points (radius 0) rigidly attached to the EE while the gripper is closed.
        pen_sum (B,): sum over time/spheres/boxes of relu(margin - sdf + r);  pen_max (B,): worst depth;
        min_clear (B,): min over time/spheres of (sdf - r) to protected boxes (negative = penetration).
        """
        q = q[:, :: self.stride]
        g = grip_closed[:, :: self.stride].float()
        if finger is None:
            finger = FINGER_OPEN + g * (FINGER_CLOSED - FINGER_OPEN)
        else:  # actual finger joint values (executed-state checks)
            finger = finger[:, :: self.stride].to(q.dtype)
        centers, radii = self.fk.spheres(q, finger)  # (B, T, S, 3), (S,)
        if self.gripper_only:
            centers, radii = centers[..., self.fk.gripper_sphere, :], radii[self.fk.gripper_sphere]
        if attached is not None:
            ee = self.fk.link_pose("robotiq_arg2f_base_link", q)  # (B, T, 4, 4)
            lin = torch.tensor([-1.0, 0.0, 1.0], device=q.device)
            grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)  # (27, 3)
            from cost import quat_rotate_inv as _qri  # local import keeps module self-contained

            qa = attached[:, 6:10]
            conj = torch.cat([qa[:, :1], -qa[:, 1:]], -1)  # rotate by q == rotate_inv by conj(q)
            pts_ee = attached[:, None, 0:3] + _qri(conj[:, None].expand(-1, 27, 4), grid * attached[:, None, 3:6])
            pts = (ee[..., None, :3, :3] @ pts_ee[:, None, :, :, None])[..., 0] + ee[..., None, :3, 3]
            has = (attached[:, 3:6].abs().sum(-1) > 0)[:, None, None] & (g > 0.5)[..., None]
            far = torch.full_like(pts, 100.0)  # inactive points: far away, contribute nothing
            pts = torch.where(has[..., None], pts, far)
            centers = torch.cat([centers, pts], dim=-2)
            radii = torch.cat([radii, torch.zeros(27, device=q.device, dtype=radii.dtype)])
        B, T, S, _ = centers.shape
        sdf = box_sdf(centers.reshape(B, T * S, 3), boxes).reshape(B, T, S, -1)  # (B, T, S, K)
        clear = sdf - radii[None, None, :, None]
        big = torch.full_like(clear, 10.0)
        clear = torch.where(protected[:, None, None, :], clear, big)
        depth = (self.margin - clear).clamp(min=0)
        return {
            "pen_sum": depth.sum(dim=(1, 2, 3)),
            "pen_max": depth.amax(dim=(1, 2, 3)),
            "min_clear": clear.amin(dim=(1, 2, 3)),
            "clear_t": clear.amin(dim=(2, 3)),  # (B, T') per-time clearance
            "min_point": clear.amin(dim=(1, 3)).argmin(dim=-1),  # (B,) index of the closest sphere/point (>=S: carried)
            "min_box": clear.amin(dim=(1, 2)).argmin(dim=-1),  # (B,) index of the closest protected box
        }
