"""Paired comparison of an arm against the per-episode MEAN of several baseline repeats (uses all repeats, honest
about within-scene noise). Reports mean diff, bootstrap 95% CI over episodes, sign-flip permutation p.
  paired_multi.py --metric skill1 --base runA runB --arms armX armY
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="skill1")
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--field", default="ok", choices=["ok", "collision"])
    a = ap.parse_args()
    A.METRIC = a.metric
    val = (lambda r: float(A.is_ok(r))) if a.field == "ok" else (lambda r: float(bool(r.get("collision"))))
    B = [A.load(r) for r in a.base]
    rng = np.random.default_rng(0)
    for arm in a.arms:
        R = A.load(arm)
        keys = sorted(set(R).intersection(*[set(b) for b in B]))
        base = np.array([np.mean([val(b[k]) for b in B]) for k in keys])
        x = np.array([val(R[k]) for k in keys])
        d = x - base
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        perm = np.mean([abs((d * rng.choice([-1, 1], len(d))).mean()) >= abs(d.mean()) - 1e-12 for _ in range(5000)])
        print(f"{arm:16s} n={len(keys)} {a.field}: arm {x.mean():.3f} vs base-mean {base.mean():.3f}  diff {d.mean():+.3f} "
              f"[{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]  perm p={perm:.3f}")


if __name__ == "__main__":
    main()
