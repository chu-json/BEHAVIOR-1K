"""One table for the difficulty sweep (queue_day5): per level, frozen rate (mean of none+probe repeats), between-scene
share (ICC), sampled support (probe: risky draws with >=1 clear sample of K), adaptive gating, and paired effects of
adaptive / bon vs the frozen mean.  Also accepts the g2_* runs as the 5 mm / tower:2 level.
  sweep_summary.py [--metric skill1] [--md]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402
from var_decomp import icc  # noqa: E402

LEVELS = [("adj 2 mm", "sw_adj002"), ("adj 5 mm", "g2_adj"), ("adj 10 mm", "sw_adj01"), ("adj 20 mm", "sw_adj02"),
          ("adj 40 mm", "sw_adj04"), ("tower 1", "sw_tow1"), ("tower 2", "g2_tow"), ("tower 3", "sw_tow3"),
          ("reach 0 cm", "reach00"), ("reach 6 cm", "reach006"), ("reach 10 cm", "reach010"), ("reach 14 cm", "reach014")]


def load(run):
    try:
        return A.load(run)
    except Exception:
        return {}


def steerlog(run):
    p = A.RUNS / run / "steer.jsonl"
    return [json.loads(x) for x in open(p)] if p.exists() else []


def paired(bases, arm, val, rng):
    keys = sorted(set(arm).intersection(*[set(b) for b in bases]))
    if not keys:
        return None
    d = np.array([val(arm[k]) - np.mean([val(b[k]) for b in bases]) for k in keys])
    boot = [rng.choice(d, len(d)).mean() for _ in range(3000)]
    perm = np.mean([abs((d * rng.choice([-1, 1], len(d))).mean()) >= abs(d.mean()) - 1e-12 for _ in range(3000)])
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="skill1")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    A.METRIC = a.metric
    val = lambda r: float(A.is_ok(r))  # noqa: E731
    rng = np.random.default_rng(0)
    hdr = ["level", "n", "frozen", "ICC", "risky draws", "support >=0/>=1cm", "bon picks clear", "adapt gated", "adapt cleared",
           "adapt vs frozen", "bon vs frozen", "guide vs frozen"]
    rows = []
    for name, pre in LEVELS:
        base = [r for r in (load(f"{pre}_none"), load(f"{pre}_probe")) if r]
        if not base:
            continue
        keys = sorted(set.intersection(*[set(b) for b in base]))
        Y = np.array([[val(b[k]) for b in base] for k in keys])
        share = icc(Y)[0] if len(base) > 1 else np.nan
        pr = steerlog(f"{pre}_probe")
        rk = [(e["best_min_clear"][i] >= 0) for e in pr for i in range(len(e["env"])) if e["k0_min_clear"][i] < 0]
        rk1 = [(e["frac_clear"][i] > 0) for e in pr for i in range(len(e["env"])) if e["k0_min_clear"][i] < 0]
        ncall = sum(len(e["env"]) for e in pr)
        bl = steerlog(f"{pre}_bon")
        bsel = [(e["min_clear"][i] >= 0) for e in bl for i in range(len(e["env"])) if e["k0_min_clear"][i] < 0]
        ad = steerlog(f"{pre}_adapt")
        g = [(e["min_clear"][i] >= 0) for e in ad for i in range(len(e["env"])) if e["risky"][i]]
        nad = sum(len(e["env"]) for e in ad)
        eff = {}
        for arm in ("adapt", "bon", "guide"):
            R = load(f"{pre}_{arm}")
            r = paired(base, R, val, rng) if R else None
            eff[arm] = f"{100 * r[0]:+.0f} [{100 * r[1]:+.0f},{100 * r[2]:+.0f}] p={r[3]:.2f}" if r else "-"
        rows.append([name, str(len(keys)), f"{Y.mean():.2f}", f"{share:.2f}",
                     f"{len(rk) / ncall:.3f}" if ncall else "-", f"{np.mean(rk):.2f}/{np.mean(rk1):.2f}" if rk else "-",
                     f"{np.mean(bsel):.2f}" if bsel else "-", f"{len(g) / nad:.3f}" if nad else "-",
                     f"{np.mean(g):.2f}" if g else "-", eff["adapt"], eff["bon"], eff["guide"]])
    if a.md:
        print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(hdr)]
        print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
        for r in rows:
            print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)))


if __name__ == "__main__":
    main()
