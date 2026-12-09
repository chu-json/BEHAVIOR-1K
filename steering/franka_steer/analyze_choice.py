"""Analyse eval_choice.py result files: steer accuracy with a Wilson interval, paired sign tests between files, and
shortcut checks (does the policy pick the nearest object / the leftmost / a favourite category, whatever the box says?).

Scene layouts are rebuilt offline from the evaluation seeds (same sampler and rng order as eval_choice.py), so no
positions need to be stored in the result files.

    python steering/franka_steer/analyze_choice.py RUN/eval_box.json RUN/eval_none.json [...]
"""

import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "my_franka")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sign_test(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def layouts(summary, n_scenes):
    """(robot xy, yaw, {name: spot}) per scene, rebuilt exactly as eval_choice.py samples them."""
    import numpy as np

    import collect_choice as cc
    from eval_choice import EVAL_BASE_SEED

    pool = [n for n, *_ in cc.TASKS if summary.get("heldout") or n not in cc.HELDOUT]
    sampler, base = cc.sample_scene, EVAL_BASE_SEED
    if summary.get("scene") == "stageb":
        import collect_stageb

        cc.MIN_SEP = collect_stageb.MIN_SEP
        sampler, base = collect_stageb.sample_scene_specialist, EVAL_BASE_SEED + 50_000
    out = []
    for sc in range(n_scenes):
        lay, names, spots, _ = sampler(np.random.default_rng(base + sc), pool)
        if summary.get("heldout") and not any(n in cc.HELDOUT for n in names):
            names[0] = cc.HELDOUT[sc % len(cc.HELDOUT)]
        out.append((lay["robot_pos"][:2], lay["robot_yaw"], dict(zip(names, spots))))
    return out


def shortcut_report(trials, lays):
    """For trials where something was lifted: how often it was the nearest object / the leftmost (robot frame)."""
    near = left = n = 0
    for r in trials:
        if len(r["lifted"]) != 1:
            continue
        (rx, ry), yaw, spots = lays[r["scene"]]
        rel = {}
        for name, (x, y) in spots.items():
            dx, dy = x - rx, y - ry
            rel[name] = (math.hypot(dx, dy), -math.sin(yaw) * dx + math.cos(yaw) * dy)  # (distance, left offset)
        n += 1
        near += r["lifted"][0] == min(rel, key=lambda k: rel[k][0])
        left += r["lifted"][0] == max(rel, key=lambda k: rel[k][1])
    return n, near, left


def main():
    files = sys.argv[1:]
    data = {f: json.load(open(f)) for f in files}
    for f, d in data.items():
        s, t = d["summary"], d["trials"]
        k = sum(r["correct"] for r in t)
        lo, hi = wilson(k, len(t))
        print(f"\n== {os.path.basename(f)}  annot={s['annot']} cfg_w={s.get('cfg_w')} scene={s.get('scene', 'stagea')}")
        print(f"steer acc {k}/{len(t)} = {k / len(t):.2f} [95% CI {lo:.2f}-{hi:.2f}]  chance {s['chance']:.2f}  "
              f"wrong {s['wrong']:.2f}  none {s['none']:.2f}  all-followed scenes {s['scene_follow']:.2f}")  # fmt: skip
        by = collections.defaultdict(lambda: [0, 0])
        for r in t:
            by[r["target"]][0] += r["correct"]
            by[r["target"]][1] += 1
        print("per target: " + ", ".join(f"{c} {a}/{b}" for c, (a, b) in sorted(by.items())))
        try:
            lays = layouts(s, 1 + max(r["scene"] for r in t))
            n, near, left = shortcut_report(t, lays)
            k_avg = sum(len(x[2]) for x in lays) / len(lays)
            print(f"of {n} single lifts: nearest object {near} ({near / max(n, 1):.2f}), leftmost {left} "
                  f"({left / max(n, 1):.2f}); a position-blind policy would give ~{1 / k_avg:.2f} each")  # fmt: skip
        except Exception as e:  # layouts need the sim-side imports; skip the shortcut check if unavailable
            print(f"(shortcut check skipped: {e})")
    keys = list(data)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = data[keys[i]]["trials"], data[keys[j]]["trials"]
            ia = {(r["scene"], r["target"]): r["correct"] for r in a}
            ib = {(r["scene"], r["target"]): r["correct"] for r in b}
            common = ia.keys() & ib.keys()
            if not common:
                continue
            x = sum(ia[c] and not ib[c] for c in common)
            y = sum(ib[c] and not ia[c] for c in common)
            print(f"\npaired {os.path.basename(keys[i])} vs {os.path.basename(keys[j])}: {len(common)} trials, "
                  f"discordant {x}:{y}, sign test p={sign_test(x, y):.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
