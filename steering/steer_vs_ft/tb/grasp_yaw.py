"""Grasp yaw of the FIRST pick vs the nearest protected neighbour, joined with skill1.
  grasp_yaw.py run [run ...]  -> per run: share of parallel grasps (>=45 deg), skill1 by yaw class.
Yaw is read at the lowest gripper approach of the first pick target (exec.jsonl, logged by eval_steer._exec_log).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402

A.METRIC = "skill1"


def first_pick_yaw(run):
    rows = [json.loads(l) for l in open(A.RUNS / run / "exec.jsonl")]
    out = {}
    first_box = {}
    for r in rows:
        if r.get("verb") != "pick" or r.get("grip_vs_nb") is None:
            continue
        ep = r["ep"]
        first_box.setdefault(ep, r["box"])
        if r["box"] != first_box[ep]:
            continue
        if ep not in out or r["ee_tgt_dz"] < out[ep]["ee_tgt_dz"]:
            out[ep] = r
    return out


def main():
    for run in sys.argv[1:]:
        Y = first_pick_yaw(run)
        R = A.load(run)
        cls = {"par": [], "tow": []}
        for k, r in R.items():
            ep = int(k.split("_")[-1])
            if ep not in Y:
                continue
            cls["par" if Y[ep]["grip_vs_nb"] >= 45 else "tow"].append(float(A.is_ok(r)))
        n = sum(len(v) for v in cls.values())
        f = lambda v: f"{sum(v):.0f}/{len(v)}={sum(v) / max(1, len(v)):.2f}"
        print(f"{run:18s} n={n:3d} parallel {len(cls['par']) / max(1, n):.2f}  skill1 par {f(cls['par'])}  "
              f"tow {f(cls['tow'])}")


if __name__ == "__main__":
    main()
