"""WiSE-FT (Wortsman et al., arXiv 2109.01903) for LeRobot checkpoints: theta = (1 - a) * theta_A + a * theta_B.

A = Stage A (wide interface) policy, B = the Stage B specialist fine-tuned from A. a = 0 gives A, a = 1 gives B.
Sweeping a traces the trade-off between specialist success and retained steerability without any retraining.
Configs and pre/post-processors (normalisation statistics) are copied from B, so B must have been fine-tuned with
the same normalisation as A or the blend mixes two input scalings (fine-tune with A's stats; see NOTES).

    python steering/franka_steer/wise_ft.py --a A/pretrained_model --b B/pretrained_model --alpha 0.5 --out DIR
"""

import argparse
import os
import shutil

from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wa = load_file(os.path.join(args.a, "model.safetensors"))
    wb = load_file(os.path.join(args.b, "model.safetensors"))
    assert wa.keys() == wb.keys(), "A and B must have the same architecture"
    out = {}
    for k, va in wa.items():
        vb = wb[k]
        out[k] = ((1 - args.alpha) * va.float() + args.alpha * vb.float()).to(vb.dtype) if vb.is_floating_point() else vb
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    shutil.copytree(args.b, args.out, ignore=shutil.ignore_patterns("model.safetensors"))
    save_file(out, os.path.join(args.out, "model.safetensors"))
    print(f"wrote {args.out} (alpha={args.alpha}, {len(out)} tensors)")


if __name__ == "__main__":
    main()
