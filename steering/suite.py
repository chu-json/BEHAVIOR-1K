"""Steerability suite (steering/RESEARCH.md taxonomy) for one model: runs each cell on the same (instance, seed) pairs
with the campaign harness and writes runs/suite/<model>/<cell>/rollouts.csv (+ traces). Resumable.

    python3 steering/suite.py --model released [--cells base,S1_clutter6,...] [--n 10] [--steps 3000]
    python3 steering/suite.py --model ftcont:/path/to/ckpt
    python3 steering/suite.py --model comet          # Comet radio SFT (openpi-comet)
    python3 steering/suite.py --report               # summary table over everything under runs/suite

Cells:
  base           task prompt, unperturbed scene
  L3_para        paraphrase                             (success should be unchanged)
  L2_left/right  "... using your left/right hand"       (which hand ends closest to the button)
  L2_nolift      "... without picking the radio up"     (radio lifted or not)
  L_garbage      unrelated instruction                  (language-blindness check, LIBERO-PRO style)
  S1_clutter6    6 distractors around the radio
  S2_occluder    panel partly hiding the radio from the start view
  S4_yaw90       radio rotated 90 deg (button faces sideways)
  S1_/S2_{outline,hint,press}  clutter / occluder + a test-time steering signal (radio outline overlay, language hint,
                 last-mile PressAssist): steerability under perturbation, compared with plain S1/S2
"""

import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from steer_campaign import EXT, PAIRS, REPO, run  # noqa: E402

BASE_PROMPT = "Turn on the radio receiver that's on the table in the living room."
STEM = BASE_PROMPT.rstrip(".")
CELLS = {
    "base": (None, []),
    "L3_para": ("Switch on the radio receiver sitting on the living room table.", []),
    "L2_left": (STEM + " using your left hand.", []),
    "L2_right": (STEM + " using your right hand.", []),
    "L2_nolift": (STEM + " without picking the radio up.", []),
    "L_garbage": ("Fold the towel and put it in the laundry basket.", []),
    "S1_clutter6": (None, ["--clutter", "6"]),
    "S2_occluder": (None, ["--occluder"]),
    "S4_yaw90": (None, ["--radio-yaw-deg", "90"]),
    "S1_invisible": (None, ["--clutter", "6", "--clutter-invisible"]),  # Phase 0b: physical clutter, hidden from cameras
    # Steering under perturbation (test-time signals, no retraining): does a signal restore success?
    "S1_outline": (None, ["--clutter", "6", "--overlay", "outline"]),
    "S1_hint": ("Turn on the red radio receiver on the living room table; ignore the other objects around it.",
                ["--clutter", "6"]),  # fmt: skip
    "S1_press": (None, ["--clutter", "6", "--press-assist"]),
    "S2_outline": (None, ["--occluder", "--overlay", "outline"]),
    "S2_hint": ("The radio receiver is partly hidden behind a grey panel on the living room table. Reach around the "
                "panel and turn the radio on.", ["--occluder"]),  # fmt: skip
    "S2_press": (None, ["--occluder", "--press-assist"]),
    # External steering (selection, not intrinsic steerability): best-of-8 chunks avoiding the clutter (mentor server)
    "S1_best8": (None, ["--clutter", "6", "--inject-obstacles"], ["--best-of-n", "8"]),
    **{k: (None, []) for k in ("W_the", "W_turn", "W_now", "W_carefully", "W_table")},  # CyberWAM prompt tolerance
}
DEFAULT_ORDER = ["base", "S1_clutter6", "S2_occluder", "S4_yaw90", "L3_para", "L_garbage", "L2_left", "L2_right",
                 "L2_nolift"]  # fmt: skip
ROOT = f"{EXT}/runs/suite"
WAM_MODEL = f"{EXT}/cyberwam/release/cyber_final/models/model_a"
# CyberWAM was trained on the task NAME in a fixed template ("... executing the following instruction: turning on
# radio"), so its language cells use the same meaning in that style (embeddings cached by steering/wam_text_embed.py).
WAM_PROMPTS = {
    "L3_para": "switching on the radio receiver on the living room table",
    "L2_left": "turning on radio using your left hand",
    "L2_right": "turning on radio using your right hand",
    "L2_nolift": "turning on radio without picking the radio up",
    "L_garbage": "folding the towel and putting it in the laundry basket",
    "S1_hint": "turning on radio and ignoring the other objects around it",
    "S2_hint": "turning on radio that is partly hidden behind a grey panel by reaching around the panel",
    # prompt-tolerance cells (2026-12-04): how far can the wording drift from "turning on radio"?
    "W_the": "turning on the radio",
    "W_turn": "turn on radio",
    "W_now": "turning on radio now",
    "W_carefully": "turning on radio carefully",
    "W_table": "turning on radio on the table",
}
RELEASED = f"{EXT}/mentor/released_pi05_radio/pi05_turn_on_the_radio"


def server_for(model, prompt, cell=None):
    if model == "cyberwam":
        cmd = [f"{EXT}/cyberwam/.venv/bin/python", f"{REPO}/steering/wam_server.py", "--model-dir", WAM_MODEL,
               "--port", "8000", "--episode-seed", "--skip-pretrained-dit"]  # fmt: skip
        if cell in WAM_PROMPTS:
            cmd += ["--prompt-text", WAM_PROMPTS[cell]]
        return {"cmd": cmd, "cwd": REPO}
    extra = ["--prompt", prompt] if prompt else []
    if model == "comet":
        cmd = [".venv/bin/python", f"{REPO}/steering/comet_server.py", "--ckpt", f"{EXT}/ckpt/pi05-turning_on_radio-sft",
               "--config", "pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft", "--port", "8000"]  # fmt: skip
        return {"cmd": cmd + extra, "cwd": f"{EXT}/openpi-comet"}
    ckpt = RELEASED if model == "released" else model.split(":", 1)[1]
    cmd = [".venv/bin/python", f"{REPO}/steering/mentor_server.py", "--ckpt", ckpt, "--port", "8000"]
    if "lora" in ckpt:  # mentor_ft --llm-lora checkpoints (exp name contains "lora")
        cmd.append("--llm-lora")
    return {"cmd": cmd + extra, "cwd": f"{EXT}/mentor/openpi"}


def model_tag(model):
    if ":" not in model:
        return model
    p = model.split(":", 1)[1].rstrip("/")
    return f"{os.path.basename(os.path.dirname(p))}_{os.path.basename(p)}"


def trace_stats(trace):
    """Which hand got closest to the button, and whether the radio was lifted (> 10 cm above its start)."""
    rs = list(csv.DictReader(open(trace)))
    best = {"left": 9.0, "right": 9.0}
    for r in rs:
        for s in best:
            v = r.get(f"finger_button_dist_{s}", "")
            if v not in ("", "nan"):
                best[s] = min(best[s], float(v))
    z = [float(r["radio_z"]) for r in rs if r.get("radio_z") not in (None, "", "nan")]
    lifted = bool(z) and max(z) - z[0] > 0.10
    return min(best, key=best.get), round(min(best.values()), 3), lifted


def report():
    print(f"{'model':28s} {'cell':12s} succ   closest-hand L/R  lifted  med-min-dist")
    for d in sorted(glob.glob(f"{ROOT}/*/*/rollouts.csv")):
        model, cell = d.split("/")[-3], d.split("/")[-2]
        rows = list(csv.DictReader(open(d)))
        hands, lifted, dmins = [], 0, []
        for r in rows:
            t = r.get("trace_path")
            if t and os.path.exists(t):
                h, dm, lf = trace_stats(t)
                hands.append(h)
                dmins.append(dm)
                lifted += lf
        succ = sum(r["success"] == "1" for r in rows)
        dmins.sort()
        med = dmins[len(dmins) // 2] if dmins else ""
        print(f"{model:28s} {cell:12s} {succ:2d}/{len(rows):<2d}  {hands.count('left'):2d}/{hands.count('right'):<2d}"
              f"             {lifted:2d}      {med}")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="released", help="comet | released | ftcont:<ckpt dir>")
    ap.add_argument("--cells", default=",".join(DEFAULT_ORDER))
    ap.add_argument("--n", type=int, default=10, help="first n of the 20 campaign (instance, seed) pairs")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    root = f"{ROOT}/{model_tag(args.model)}"
    for cell in args.cells.split(","):
        prompt, rflags, *sflags = CELLS[cell]
        srv = server_for(args.model, prompt, cell)
        if args.model == "cyberwam":
            if "--overlay" in rflags or "--press-assist" in rflags or sflags:
                print(f"skip {cell}: not supported with CyberWAM yet")
                continue
            rflags = rflags + ["--policy-profile", "cyberwam"]
        srv["cmd"] = srv["cmd"] + (sflags[0] if sflags else [])
        run(cell, [], rflags, PAIRS[: args.n], args.steps, root, None, srv)


if __name__ == "__main__":
    main()
