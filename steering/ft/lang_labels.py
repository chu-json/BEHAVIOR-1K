"""Language labels for the language-labelled fine-tune (steering/RESEARCH.md plan 2026-11-30, item 3).

Human radio demos: the hand holding the radio at its highest point (gripper widths in the state, radio z from
task_info column 13) -> "... using your left/right hand." Scripted PressAssist demos (no pickup) ->
"... without picking the radio up." Each labelled episode keeps the plain task prompt as an alternative (50/50 per
sample), so the default prompt keeps its meaning.

    python3 steering/ft/lang_labels.py --out /home/behavior/ext/data/lang_labels.json [--scripted DIR ...]
Writes {root_dir: {episode_id: [task_prompt, labelled_prompt]}}; mentor_ft.py train --prompt-labels uses it.
"""

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radio_data  # noqa: E402

STEM = radio_data.RADIO_PROMPT.rstrip(".")
HAND = {"left": STEM + " using your left hand.", "right": STEM + " using your right hand."}
NOLIFT = STEM + " without picking the radio up."
RADIO_Z = 13  # task_info column: radio z (0.534 on the table)


def hand_label(npz):
    d = np.load(npz)
    k = int(d["task_info"][:, RADIO_Z].argmax())
    gl, gr = d["state"][k, 14], d["state"][k, 22]  # finger widths; open ~0.1
    return "right" if gr < gl - 0.02 else "left" if gl < gr - 0.02 else None


def eid(path):
    return int(os.path.basename(path)[3:11])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scripted", nargs="*", default=[])
    ap.add_argument("--label-only", action="store_true", help="always the labelled prompt (no 50/50 with the task prompt)")
    args = ap.parse_args()
    out, c = {}, collections.Counter()
    human = {}
    for f in sorted(glob.glob(f"{radio_data.DATA}/ep_*[0-9].npz")):
        h = hand_label(f)
        c[h] += 1
        if h:
            human[eid(f)] = HAND[h] if args.label_only else [radio_data.RADIO_PROMPT, HAND[h]]
    out[radio_data.DATA] = human
    for root in args.scripted:
        eps = {eid(f): (NOLIFT if args.label_only else [radio_data.RADIO_PROMPT, NOLIFT]) for f in sorted(glob.glob(f"{root}/ep_*[0-9].npz"))}
        out[root] = eps
        c[f"nolift:{os.path.basename(root)}"] = len(eps)
    json.dump({r: {str(k): v for k, v in m.items()} for r, m in out.items()}, open(args.out, "w"), indent=1)
    print(dict(c))


if __name__ == "__main__":
    main()
