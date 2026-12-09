"""E1 data: "pick the annotated object" on the Franka tabletop (steering/PLAN_steerable_policy.md, testbed T1).

Each episode puts K (3-5) of the my_franka 12-object set at reachable, non-overlapping spots in front of the robot,
picks one at random as the target, and runs the scripted Markov pick expert (my_franka/pick_common.Expert) on it.
"Ambiguity by construction": the scene alone does not say which object to pick; only the annotation (drawn at
training time from the stored boxes) does. Nothing is drawn here, so the annotation style (box / mask tint / point)
can be chosen later without re-collecting.

Saved per successful episode (<out>/ep_<id>.npz):
  wrist (T, 128, 128, 3) uint8, ext (T, 128, 128, 3) wrist and exterior camera RGB (rendered at 224, stored at 128)
  eef (T, 3), fingers (T, 2), prev_grip (T,), grasping (T,)    proprio (base frame)
  action (T, 4)                                       expert action: dpos(3) + gripper(+1 open / -1 close)
  boxes (T, K, 4)                                     each object's projected 3D AABB in the stored ext image (x1 y1 x2 y2)
  obj_pos (T, K, 3)                                   object centres in the base frame
  names (K,), target (int)                            object names and the target index
Held-out categories (never placed in training data): HELDOUT.

    cd my_franka && OMNIGIBSON_HEADLESS=1 python ../steering/franka_steer/collect_choice.py --episodes 20 --out DIR
"""

import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FRANKA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "my_franka")
sys.path[:0] = [FRANKA]

import numpy as np  # noqa: E402
import torch as th  # noqa: E402

import omnigibson as og  # noqa: E402
import omnigibson.utils.transform_utils as T  # noqa: E402
from omnigibson.controllers import IsGraspingState  # noqa: E402

import pick_common as pc  # noqa: E402
from pi0_zero_shot_eval import TASKS, aim_exterior_cam, parking_spot  # noqa: E402
from vlm_harness_eval import build_harness_cfg, project  # noqa: E402

S = 224  # render resolution (both cameras, square)
STORE = 128  # stored / training resolution (disk: ~3 MB per episode); boxes are scaled to it
HELDOUT = ("lemon", "toy_figure")  # categories kept out of training data (target and distractor generalisation)
MIN_SEP = 0.11  # minimum distance between object centres (m)


def build_cfg_224():
    cfg = build_harness_cfg()
    r = cfg["robots"][0]
    r["obs_modalities"] = ["rgb"]
    r["sensor_config"] = {"VisionSensor": {"sensor_kwargs": {"image_height": S, "image_width": S}}}
    ext = cfg["env"]["external_sensors"][0]
    ext["modalities"] = ["rgb"]
    ext["sensor_kwargs"] = {"image_height": S, "image_width": S}
    return cfg


def sample_scene(rng, names_pool, k_range=(3, 5)):
    """Robot layout (from pick_common) + K object spots reachable from it, at least MIN_SEP apart."""
    while True:
        lay = pc.sample_layout(rng)
        rx, ry, _ = lay["robot_pos"]
        k = int(rng.integers(k_range[0], k_range[1] + 1))
        spots = []
        for _ in range(200):
            dist = rng.uniform(*pc.APPLE_DIST)
            bearing = lay["robot_yaw"] + rng.uniform(-pc.APPLE_BEARING, pc.APPLE_BEARING)
            x, y = rx + dist * math.cos(bearing), ry + dist * math.sin(bearing)
            on_table = (pc.TABLE_X[0] + pc.TABLE_MARGIN < x < pc.TABLE_X[1] - pc.TABLE_MARGIN) and (
                pc.TABLE_Y[0] + pc.TABLE_MARGIN < y < pc.TABLE_Y[1] - pc.TABLE_MARGIN
            )
            if on_table and all(math.hypot(x - a, y - b) > MIN_SEP for a, b in spots):
                spots.append((x, y))
                if len(spots) == k:
                    break
        if len(spots) == k:
            names = list(rng.choice(names_pool, size=k, replace=False))
            return lay, names, spots, int(rng.integers(k))


def _small(img):
    import cv2

    return cv2.resize(img, (STORE, STORE), interpolation=cv2.INTER_AREA)


def scale_box(box):
    """Render-resolution box -> STORE-resolution box (invisible boxes stay at -1)."""
    return box if box[0] < 0 else [v * STORE / S for v in box]


def aabb_box(cam, obj):
    lo, hi = obj.aabb
    pts = [project(cam, th.tensor([x, y, z])) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    pts = [p for p in pts if p is not None]
    if not pts:
        return [-1.0, -1.0, -1.0, -1.0]
    us, vs = zip(*pts)
    return [min(us), min(vs), max(us), max(vs)]


def setup_scene(env, objs, ext, lay, names, spots, tgt, yaw_seed):
    """Reset and place robot + objects; @tgt is the expert's target (placed via pick_common). Distractor yaws come from
    @yaw_seed so the same scene can be rebuilt with a different target (evaluation)."""
    yrng = np.random.default_rng(yaw_seed)
    env.reset()
    for kk, (n, *_) in enumerate(TASKS):
        objs[n].set_position_orientation(position=th.tensor(parking_spot(kk)), orientation=th.tensor([0, 0, 0, 1.0]))
        objs[n].keep_still()
    pc.TARGET_NAME = f"obj_{names[tgt]}"
    lay = dict(lay, apple_pos=[spots[tgt][0], spots[tgt][1], pc.TABLE_TOP_Z + 0.08])
    pc.place_layout(env, lay)  # robot + target
    # every object, target included, gets its seeded random yaw: v1 left the target at identity orientation, which
    # leaked the target identity (no-annotation control 0.42 vs chance 0.26; NOTES 2026-12-08)
    for n, (x, y) in zip(names, spots):
        yaw = float(yrng.uniform(0, 2 * math.pi))
        q = T.euler2quat(th.tensor([0.0, 0.0, yaw]))
        objs[n].set_position_orientation(position=th.tensor([x, y, pc.TABLE_TOP_Z + 0.08]), orientation=q,
                                         frame="scene")  # fmt: skip
        objs[n].keep_still()
    aim_exterior_cam(ext, lay)
    robot = env.scene.robots[0]
    hold = robot.get_relative_eef_pose()[0].clone()
    for _ in range(40):  # settle
        env.step(pc.to_env_action(env, {"eef": robot.get_relative_eef_pose()[0]},
                                  th.cat([hold - robot.get_relative_eef_pose()[0], th.tensor([pc.OPEN])])))  # fmt: skip
    return robot


def run_episode(env, objs, wrist, ext, rng, names_pool):
    lay, names, spots, tgt = sample_scene(rng, names_pool)
    robot = setup_scene(env, objs, ext, lay, names, spots, tgt, int(rng.integers(1 << 30)))
    target = objs[names[tgt]]
    rest_z = target.get_position_orientation()[0][2].item()
    expert, prev = pc.Expert(), pc.OPEN
    rec = {k: [] for k in ("wrist", "ext", "eef", "fingers", "prev_grip", "grasping", "action", "boxes", "obj_pos")}
    for _ in range(pc.MAX_EPISODE_STEPS):
        s = pc.get_state(env, prev)
        a = expert.act(s)
        rec["wrist"].append(_small(wrist.get_obs()[0]["rgb"][..., :3].cpu().numpy().astype(np.uint8)))
        rec["ext"].append(_small(ext.get_obs()[0]["rgb"][..., :3].cpu().numpy().astype(np.uint8)))
        rec["eef"].append(s["eef"].numpy())
        rec["fingers"].append(s["fingers"].numpy())
        rec["prev_grip"].append(s["prev_grip"])
        rec["grasping"].append(s["grasping"])
        rec["action"].append(a.numpy())
        rec["boxes"].append([scale_box(aabb_box(ext, objs[n])) for n in names])
        rec["obj_pos"].append([pc.to_base(robot, objs[n].get_position_orientation()[0]).numpy() for n in names])
        env.step(pc.to_env_action(env, s, a))
        prev = float(a[3])
        if expert.done:
            break
    grasp_ok = robot.is_grasping(candidate_obj=target) == IsGraspingState.TRUE
    lifted = target.get_position_orientation()[0][2].item() - rest_z
    # wrong-object check: did any distractor leave the table surface?
    disturbed = [n for n in names if n != names[tgt] and objs[n].get_position_orientation()[0][2].item() > rest_z + 0.05]
    ok = bool(grasp_ok and lifted > pc.SUCCESS_LIFT and not disturbed)
    return ok, rec, names, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heldout", action="store_true", help="draw scenes from the held-out categories too (eval data)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = og.Environment(configs=build_cfg_224())
    robot = env.scene.robots[0]
    wrist = list(robot.sensors.values())[0]
    ext = env.external_sensors[0]["ext_cam"]  # same access as my_franka/pi0_zero_shot_eval.py
    objs = {n: env.scene.object_registry("name", f"obj_{n}") for n, *_ in TASKS}
    pool = [n for n, *_ in TASKS if args.heldout or n not in HELDOUT]
    rng = np.random.default_rng(args.seed)
    t0, ok_n = time.time(), 0
    for e in range(args.episodes):
        ok, rec, names, tgt = run_episode(env, objs, wrist, ext, rng, pool)
        if ok:
            ok_n += 1
            np.savez_compressed(os.path.join(args.out, f"ep_{args.seed:03d}_{e:05d}.npz"),
                                **{k: np.asarray(v) for k, v in rec.items()}, names=np.array(names), target=tgt)  # fmt: skip
        print(f"ep {e} target={names[tgt]} of {names} ok={ok} steps={len(rec['action'])} | "
              f"{ok_n}/{e + 1} | {(e + 1) / (time.time() - t0) * 60:.1f} ep/min", flush=True)
    og.shutdown()


if __name__ == "__main__":
    main()
