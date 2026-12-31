"""One table of every condition x arm we have (percent success), paired against the frozen policy.
  all_results.py [--metric skill1|task]
Cell = arm success % on the scenes it shares with the frozen runs; (Δ vs frozen, * = 95% bootstrap CI excludes 0).
Repeats of an arm are averaged per scene. Frozen = mean of the steering-off repeats (none, probe: probe never changes actions)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402
import check_run as C  # noqa: E402

ARMS = ["Frozen", "Risk-gated guidance", "Always-on guidance", "Grasp-mode guidance", "Best-of-8 (baseline)", "FT-Mix", "FT-Clean",
        "FT-Adjacent 8k", "FT-Adjacent 16k", "FT-Adj+Clean 16k"]


def FT(f):
    # tower: join the 0-119 and 120-209 scene ranges, as the frozen/steering tower runs already do
    x = (lambda p, r: f"{p}_{f}_none{r}+{p}_tow3x_none{r}") if f == "tow3" else (lambda p, r: f"{p}_{f}_none{r}")
    return {"FT-Mix": [x("ftmix", ""), x("ftmix", "_r2")], "FT-Clean": [x("ftclean", ""), x("ftclean", "_r2")],
            "FT-Adjacent 8k": [x("ftadj8k", ""), x("ftadj8k", "_r2")], "FT-Adjacent 16k": [x("ftadj16k", ""), x("ftadj16k", "_r2")],
            "FT-Adj+Clean 16k": [x("ftadjcl16k", ""), x("ftadjcl16k", "_r2")]}


ROWS = [
    ("Clean, first 30 scenes", ["gateA_none", "gateA_none_r2", "gateA_none_r3"],
     {"Risk-gated guidance": ["clean_adaptsa"], "Always-on guidance": ["clean_guide"], "Best-of-8 (baseline)": ["clean_bon"], **FT("clean")}),
    ("Clean, 60 scenes (new frozen runs)", ["fz_clean_none", "fz_clean_none_r2"],
     {**FT("clean"), "Risk-gated guidance": ["fz_clean_adapt"],
      "FT-Mix": ["ftmix_clean_none+ftmix_clean2_none", "ftmix_clean_none_r2+ftmix_clean2_none_r2"],
      "FT-Clean": ["ftclean_clean_none+ftclean_clean2_none", "ftclean_clean_none_r2+ftclean_clean2_none_r2"]}),
    ("Neighbour gap 2 mm", ["sw_adj002_none", "sw_adj002_probe"],
     {"Risk-gated guidance": ["sw_adj002_adapt", "sw_adj002_adapt_r2"], "Grasp-mode guidance": ["sw_adj002_gmode", "sw_adj002_gmode_r2"],
      "Best-of-8 (baseline)": ["sw_adj002_bon"]}),
    ("Neighbour gap 5 mm", ["g2_adj_none", "g2_adj_probe"],
     {"Risk-gated guidance": ["g2_adj_adapt", "g2_adj_adapt_r2"], "Always-on guidance": ["g2_adj_guide"],
      "Grasp-mode guidance": ["g2_adj_gmode", "g2_adj_gmode_r2"], "Best-of-8 (baseline)": ["g2_adj_bon"], **FT("adj5")}),
    ("Neighbour gap 10 mm", ["sw_adj01_none", "sw_adj01_probe"],
     {"Risk-gated guidance": ["sw_adj01_adapt"], "Grasp-mode guidance": ["sw_adj01_gmode"], "Best-of-8 (baseline)": ["sw_adj01_bon"]}),
    ("Neighbour gap 20 mm", ["sw_adj02_none", "sw_adj02_probe"],
     {"Risk-gated guidance": ["sw_adj02_adapt"], "Grasp-mode guidance": ["sw_adj02_gmode"], "Best-of-8 (baseline)": ["sw_adj02_bon"]}),
    ("Neighbour gap 40 mm", ["sw_adj04_none", "sw_adj04_probe"],
     {"Risk-gated guidance": ["sw_adj04_adapt"], "Best-of-8 (baseline)": ["sw_adj04_bon"]}),
    ("Tower of 1 beside path", ["sw_tow1_none", "sw_tow1_probe"],
     {"Risk-gated guidance": ["sw_tow1_adapt"], "Best-of-8 (baseline)": ["sw_tow1_bon"]}),
    ("Tower of 2 beside path", ["g2_tow_none", "g2_tow_probe"],
     {"Risk-gated guidance": ["g2_tow_adapt"], "Always-on guidance": ["g2_tow_guide"], "Best-of-8 (baseline)": ["g2_tow_bon"]}),
    ("Tower of 3 beside path", ["sw_tow3_none", "sw_tow3_probe"],
     {"Risk-gated guidance": ["sw_tow3_adapt", "sw_tow3_adapt_r2"], "Best-of-8 (baseline)": ["sw_tow3_bon"], **FT("tow3")}),
    ("Target moved 0 cm (control)", ["reach00_none", "reach00_probe"],
     {"Risk-gated guidance": ["reach00_adapt"], "Best-of-8 (baseline)": ["reach00_bon"]}),
    ("Target moved 6 cm toward base", ["reach006_none", "reach006_probe"],
     {"Risk-gated guidance": ["reach006_adapt"], "Best-of-8 (baseline)": ["reach006_bon"]}),
    ("Target moved 10 cm toward base", ["reach010_none", "reach010_probe"],
     {"Risk-gated guidance": ["reach010_adapt"], "Best-of-8 (baseline)": ["reach010_bon_r"]}),
    ("Target moved 14 cm toward base", ["reach014_none", "reach014_probe"],
     {"Risk-gated guidance": ["reach014_adapt", "reach014_adapt_r2"], "Best-of-8 (baseline)": ["reach014_bon"], **FT("reach14")}),
]


def load(r):
    try:
        return A.load(r)
    except Exception:
        return {}


def per_scene(runs, val):
    R = [x for x in map(load, C.done(runs)) if x]  # never a half-finished run
    if not R:
        return {}
    ks = set.intersection(*[set(x) for x in R])
    return {k: np.mean([val(x[k]) for x in R]) for k in ks}


def table(metric):
    """rows of (condition, n, [cell per arm]); cell = (pct, delta, significant, n_if_different) or None"""
    A.METRIC = metric
    val = lambda r: float(A.is_ok(r))  # noqa: E731
    rng = np.random.default_rng(0)
    out = []
    for name, fr, arms in ROWS:
        base = per_scene(fr, val)
        if not base:
            continue
        cells = [(100 * np.mean(list(base.values())), None, False, None)]
        for arm in ARMS[1:]:
            x = per_scene(arms[arm], val) if arm in arms else {}
            ks = sorted(set(x) & set(base))
            if not ks:
                cells.append(None)
                continue
            d = np.array([x[k] - base[k] for k in ks])
            boot = [rng.choice(d, len(d)).mean() for _ in range(3000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            cells.append((100 * np.mean([x[k] for k in ks]), 100 * d.mean(), lo > 0 or hi < 0,
                          len(ks) if len(ks) != len(base) else None))
        out.append((name, len(base), cells))
    A.METRIC = "task"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="skill1")
    a = ap.parse_args()
    print("| Scene condition | n | " + " | ".join(ARMS) + " |")
    print("|---|---|" + "---|" * len(ARMS))
    for name, n, cells in table(a.metric):
        txt = [f"{cells[0][0]:.0f}"] + ["—" if c is None else
               f"{c[0]:.0f} ({c[1]:+.0f}{'*' if c[2] else ''}{f', n={c[3]}' if c[3] else ''})" for c in cells[1:]]
        print(f"| {name} | {n} | " + " | ".join(txt) + " |")


if __name__ == "__main__":
    main()
