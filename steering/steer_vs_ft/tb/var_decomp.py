"""Between- vs within-scene variance of a binary outcome over repeated runs of the SAME condition (H-var, IDEAS 3.1).
One-way random-effects ANOVA estimate (ICC(1)) with a scene bootstrap CI.
  var_decomp.py --metric skill1 [--field ok|collision] runA runB [runC ...]
between share = sigma_b^2 / (sigma_b^2 + sigma_w^2): 1 = outcome fixed by the scene, 0 = pure run-to-run noise.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402


def icc(Y):
    """Y: (scenes, repeats) 0/1 array -> (between share, overall mean)."""
    n, k = Y.shape
    m = Y.mean(1)
    msb = k * np.var(m, ddof=1)
    msw = ((Y - m[:, None]) ** 2).sum() / (n * (k - 1))
    sb = max(0.0, (msb - msw) / k)
    return (sb / (sb + msw) if sb + msw > 0 else np.nan), Y.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="skill1")
    ap.add_argument("--field", default="ok", choices=["ok", "collision"])
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    A.METRIC = a.metric
    val = (lambda r: float(A.is_ok(r))) if a.field == "ok" else (lambda r: float(bool(r.get("collision"))))
    R = [A.load(r) for r in a.runs]
    keys = sorted(set.intersection(*[set(r) for r in R]))
    Y = np.array([[val(r[k]) for r in R] for k in keys])
    share, mean = icc(Y)
    rng = np.random.default_rng(0)
    bs = [icc(Y[rng.integers(0, len(Y), len(Y))])[0] for _ in range(2000)]
    always = int((Y.min(1) == 1).sum())
    never = int((Y.max(1) == 0).sum())
    print(f"n={len(keys)} repeats={len(R)} {a.metric}/{a.field}: mean {mean:.3f}  between-scene share {share:.2f} "
          f"[{np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}]  all-1 {always}  all-0 {never}  "
          f"discordant {len(keys) - always - never}")


if __name__ == "__main__":
    main()
