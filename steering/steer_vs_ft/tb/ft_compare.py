"""Paired FT-vs-frozen-vs-steering table on the same scenes.
  ft_compare.py [--metric skill1|task] [--md]
Frozen = mean over the frozen repeats (none [+probe, which never changes actions]); FT arms = mean of their 2 repeats.
Effects are paired per scene key vs the frozen mean (bootstrap 95% CI, sign-flip permutation p)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402

FAM = [  # name, frozen runs, steering/baseline runs, FT prefixes
    ("clean", ["gateA_none", "gateA_none_r2", "gateA_none_r3"], {"guide": ["clean_guide"], "adapt": ["clean_adaptsa"], "bon": ["clean_bon"]}, "clean"),
    ("reach 14 cm", ["reach014_none", "reach014_probe"], {"adapt": ["reach014_adapt"], "bon": ["reach014_bon"]}, "reach14"),
    ("adj 5 mm", ["g2_adj_none", "g2_adj_probe"],
     {"adapt": ["g2_adj_adapt", "g2_adj_adapt_r2"], "gmode": ["g2_adj_gmode", "g2_adj_gmode_r2"], "guide": ["g2_adj_guide"],
      "bon": ["g2_adj_bon"]}, "adj5"),
    ("tower 3", ["sw_tow3_none", "sw_tow3_probe"], {"adapt": ["sw_tow3_adapt"], "bon": ["sw_tow3_bon"]}, "tow3"),
]


def load(run):
    try:
        return A.load(run)
    except Exception:
        return {}


def mean_runs(runs, val):
    R = [r for r in map(load, runs) if r]
    if not R:
        return {}
    keys = set.intersection(*[set(r) for r in R])
    return {k: np.mean([val(r[k]) for r in R]) for k in keys}


def paired(base, arm, rng):
    keys = sorted(set(base) & set(arm))
    if not keys:
        return None
    d = np.array([arm[k] - base[k] for k in keys])
    boot = [rng.choice(d, len(d)).mean() for _ in range(3000)]
    perm = np.mean([abs((d * rng.choice([-1, 1], len(d))).mean()) >= abs(d.mean()) - 1e-12 for _ in range(3000)])
    return len(keys), np.mean([base[k] for k in keys]), np.mean([arm[k] for k in keys]), d.mean(), \
        np.percentile(boot, 2.5), np.percentile(boot, 97.5), perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="skill1")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    A.METRIC = a.metric
    val = lambda r: float(A.is_ok(r))  # noqa: E731
    rng = np.random.default_rng(0)
    print(f"metric={a.metric}")
    print("| family | arm | n paired | frozen | arm | diff [95% CI] | p |")
    print("|---|---|---|---|---|---|---|")
    for name, fr, steer, ft in FAM:
        base = mean_runs(fr, val)
        arms = dict(steer)
        for m in ("ftmix", "ftclean"):
            arms[m] = [f"{m}_{ft}_none", f"{m}_{ft}_none_r2"]
            if ft == "tow3":
                arms[m + " (120-209)"] = [f"{m}_tow3x_none", f"{m}_tow3x_none_r2"]
        for arm, runs in arms.items():
            r = paired(base, mean_runs(runs, val), rng)
            if r:
                n, b, x, d, lo, hi, p = r
                print(f"| {name} | {arm} | {n} | {b:.2f} | {x:.2f} | {100*d:+.0f} [{100*lo:+.0f},{100*hi:+.0f}] | {p:.3f} |")
            else:
                print(f"| {name} | {arm} | 0 | - | - | - | - |")


if __name__ == "__main__":
    main()
