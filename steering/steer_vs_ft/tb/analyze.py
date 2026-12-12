"""Summarize ToyBlocks eval runs and compare conditions on paired source episodes.

python analyze.py RUN [RUN ...] [--pair A B ...]      (RUN = name under /home/behavior/ext/toyblocks/runs)
Per run: n, success (clean: goal reached, no collision), collision rate, success ignoring collisions (if logged),
partial progress, sub-goal success per skill, oracle_stuck, mean predicted min clearance (steer.jsonl, if present).
Pairs: exact two-sided sign test on discordant episodes + bootstrap 95% CI of the paired success difference.
"""

from __future__ import annotations

import os
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

RUNS = Path(os.environ.get("TB_RUNS", "/home/behavior/ext/toyblocks/runs"))


def load(run: str) -> dict[str, dict]:
    if "+" in run:  # union of several runs (e.g. a top-up run over more episodes)
        out = {}
        for part in run.split("+"):
            out.update(load(part))
        return out
    recs = {}
    files = sorted((RUNS / run).rglob("eval_episodes.json"))
    merged = [f for f in files if "merged" in str(f)]
    for f in merged or files:
        data = json.load(open(f))
        rows = data if isinstance(data, list) else data.get("episodes", data.get("rows", []))
        for r in rows:
            eid = str(r.get("source_dataset_episode_id") or r.get("source_dataset_episode_idx") or r.get("episode_id")
                      or r.get("episode_index"))
            eid = re.sub(r"__.*$", "", eid)  # strip perturbation suffix -> pairable across conditions
            recs[eid] = r
    return recs


METRIC = "task"  # task: success_once (whole task, no knock) | skill1: first pick + its place both succeed, no knock


def is_ok(r) -> bool:
    if METRIC == "skill1":
        sg = list(zip(r.get("sub_goals") or [], r.get("sub_goal_success") or []))
        return len(sg) >= 2 and sg[0][0].startswith("pick") and sg[1][0].startswith("place") and sg[0][1] and sg[1][1]
    return bool(g(r, "success_once", default=0))


def g(r, *keys, default=np.nan):
    for k in keys:
        if k in r and r[k] is not None:
            return r[k]
        m = r.get("metrics", {})
        if k in m and m[k] is not None:
            return m[k]
    return default


def sign_test(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summary(run: str, recs: dict) -> dict:
    s = np.array([float(is_ok(r)) for r in recs.values()])
    col = np.array([float(bool(g(r, "collision", default=0))) for r in recs.values()])
    pp = np.array([float(g(r, "partial_progress")) for r in recs.values()])
    stuck = np.array([float(bool(g(r, "oracle_stuck", default=0))) for r in recs.values()])
    out = {"run": run, "n": len(recs), "success": s.mean() if len(s) else np.nan, "succ_k": int(s.sum()),
           "collision": col.mean() if len(col) else np.nan, "partial": np.nanmean(pp) if len(pp) else np.nan,
           "oracle_stuck": stuck.mean() if len(stuck) else np.nan}
    sk: dict[str, list] = {}
    for r in recs.values():
        for name, ok in zip(g(r, "sub_goals", default=[]) or [], g(r, "sub_goal_success", default=[]) or []):
            sk.setdefault(name.split()[0], []).append(bool(ok))
    out["skills"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(sk.items())}
    st = RUNS / run / "steer.jsonl"
    if st.exists():
        mc = [c for line in open(st) for c in json.loads(line)["min_clear"]]
        out["pred_min_clear_p10"] = float(np.percentile(mc, 10)) if mc else np.nan
        out["pred_pen_frac"] = float(np.mean(np.array(mc) < 0)) if mc else np.nan
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def compare(a: str, A: dict, b: str, Bd: dict, rng=np.random.default_rng(0)):
    keys = sorted(set(A) & set(Bd))
    sa = np.array([is_ok(A[k]) for k in keys])
    sb = np.array([is_ok(Bd[k]) for k in keys])
    sa, sb = sa.astype(bool), sb.astype(bool)
    if not len(keys):
        print(f"  {b} vs {a}: no paired episodes"); return
    b_only, a_only = int((sb & ~sa).sum()), int((sa & ~sb).sum())
    d = sb.astype(float) - sa.astype(float)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)] if len(d) else [np.nan]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  {b} vs {a}: n={len(keys)}  {sb.sum()} vs {sa.sum()}  +{b_only}/-{a_only}  "
          f"sign p={sign_test(b_only, a_only):.3f}  diff={d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pair", nargs="*", default=[])
    ap.add_argument("--metric", default="task", choices=["task", "skill1"])
    a = ap.parse_args()
    global METRIC
    METRIC = a.metric
    data = {r: load(r) for r in a.runs}
    for r in a.runs:
        s = summary(r, data[r])
        lo, hi = wilson(s["succ_k"], s["n"])
        extra = "" if "pred_pen_frac" not in s else \
            f"  pred: pen-frac {s['pred_pen_frac']:.2f} minclear-p10 {s['pred_min_clear_p10']:+.3f}"
        print(f"{r:28s} n={s['n']:3d} success {s['succ_k']}/{s['n']} = {s['success']:.2f} [{lo:.2f},{hi:.2f}]  "
              f"collision {s['collision']:.2f}  partial {s['partial']:+.2f}  stuck {s['oracle_stuck']:.2f}  "
              f"skills {s['skills']}{extra}")
    pairs = a.pair or ([(a.runs[0], r) for r in a.runs[1:]])
    if a.pair:
        pairs = list(zip(a.pair[::2], a.pair[1::2]))
    for x, y in pairs:
        compare(x, data[x], y, data[y])


if __name__ == "__main__":
    main()
