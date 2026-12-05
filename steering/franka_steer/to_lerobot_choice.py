"""Convert collect_choice.py episodes into a LeRobot dataset with the target annotation drawn on the exterior image.

    python steering/franka_steer/to_lerobot_choice.py --src DIR --annot box --name choice_box
      --annot box|point|tint|none   (none = control: the policy cannot know which object is the target)
      --text-frac F                 fraction of episodes stored WITHOUT the drawn annotation (Point-VLA-style
                                    text-only co-training; keeps the default behaviour; default 0)
Output: my_franka/data/lerobot/<name>/   (frames stored as video to save disk; train with --dataset.video_backend=pyav)
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from annot import annotate, resize  # noqa: E402

FRANKA_DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "my_franka", "data", "lerobot")
SIZE = 128
FEATURES = {
    "observation.images.ext": {"dtype": "video", "shape": [SIZE, SIZE, 3], "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": [SIZE, SIZE, 3], "names": ["height", "width", "channels"]},
    "observation.state": {
        "dtype": "float32", "shape": [7],
        "names": ["eef_x", "eef_y", "eef_z", "finger_l", "finger_r", "prev_gripper_cmd", "is_grasping"],
    },
    "action": {"dtype": "float32", "shape": [4], "names": ["dx", "dy", "dz", "gripper"]},
}  # fmt: skip


def frame_inputs(ep, t, annot, scale):
    ext = annotate(ep["ext"][t], ep["boxes"][t][int(ep["target"])], annot)
    state = np.concatenate([ep["eef"][t], ep["fingers"][t], [ep["prev_grip"][t], ep["grasping"][t]]]).astype(np.float32)
    return resize(ext, SIZE), resize(ep["wrist"][t], SIZE), state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--annot", default="box", choices=["box", "point", "tint", "none"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--text-frac", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=None)
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = os.path.join(FRANKA_DATA, args.name)
    if os.path.exists(root):
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=f"local/{args.name}", fps=30, features=FEATURES, root=root,
                               robot_type="franka", use_videos=True, image_writer_threads=8)  # fmt: skip
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(args.src, "ep_*.npz")))[: args.max]
    for n, f in enumerate(files):
        ep = dict(np.load(f))
        style = "none" if rng.random() < args.text_frac else args.annot
        task = "pick up the marked object" if style != "none" else "pick up an object"
        for t in range(len(ep["action"])):
            ext, wrist, state = frame_inputs(ep, t, style, None)
            ds.add_frame({"observation.images.ext": ext, "observation.images.wrist": wrist, "observation.state": state,
                          "action": ep["action"][t].astype(np.float32), "task": task})  # fmt: skip
        ds.save_episode()
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(files)} episodes", flush=True)
    ds.finalize()
    print(f"wrote {len(files)} episodes to {root} (annot={args.annot}, text_frac={args.text_frac})")


if __name__ == "__main__":
    main()
