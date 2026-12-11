"""Paired comparison of two models' run_rollouts.py results on the same (instance, seed) pairs (forgetting test,
steering/queue_forget.sh). Uses the per-rollout Q score (fraction of goal conditions met at the end).

Reports per model: mean Q with a bootstrap 95% CI, full successes (Q = 1), rollouts with any progress (Q > 0).
Paired: mean Q difference with a bootstrap CI over pairs, sign test on pairs where the two models differ, and the
same sign test on "any progress" (McNemar-style).

    python steering/analyze_forget.py RUNS/pt50_picking_up_trash RUNS/sft_picking_up_trash [more pairs ...]
"""

import csv
import math
import os
import random
import sys


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "rollouts.csv"))))
    return {(r["instance_id"], r["seed"]): float(r["q_score"] or 0) for r in rows}


def sign_test(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def boot_ci(xs, n=10000, seed=0):
    rng = random.Random(seed)
    m = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def main():
    dirs = sys.argv[1:]
    assert len(dirs) % 2 == 0, "give directories in (A, B) pairs"
    for a_dir, b_dir in zip(dirs[::2], dirs[1::2]):
        a, b = load(a_dir), load(b_dir)
        keys = sorted(a.keys() & b.keys(), key=lambda k: (int(k[1]), int(k[0])))
        qa, qb = [a[k] for k in keys], [b[k] for k in keys]
        print(f"\n== {os.path.basename(a_dir)} vs {os.path.basename(b_dir)}: {len(keys)} paired rollouts")
        for name, q in ((os.path.basename(a_dir), qa), (os.path.basename(b_dir), qb)):
            lo, hi = boot_ci(q)
            print(f"  {name:32s} mean Q {sum(q) / len(q):.3f} [{lo:.3f}-{hi:.3f}]  full {sum(x == 1 for x in q)}"
                  f"  any progress {sum(x > 0 for x in q)}")  # fmt: skip
        d = [x - y for x, y in zip(qa, qb)]
        lo, hi = boot_ci(d)
        better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
        print(f"  paired mean Q difference (A - B) {sum(d) / len(d):+.3f} [{lo:+.3f} {hi:+.3f}]; "
              f"A higher {better}, B higher {worse}, sign test p={sign_test(better, worse):.4f}")  # fmt: skip
        pa = sum(x > 0 and y == 0 for x, y in zip(qa, qb))
        pb = sum(y > 0 and x == 0 for x, y in zip(qa, qb))
        print(f"  any progress: only A {pa}, only B {pb}, p={sign_test(pa, pb):.4f}")


if __name__ == "__main__":
    main()
