"""Training diagnostics + budget accounting for the FT arms (pushed to results/ft_diag/).
Reads each run's offline wandb history (loss curves) and train_stdout.log (episodes/samples after all filters).
  ft_diag.py [--out DIR]"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

RF = Path("/home/behavior/ext/toyblocks/runs_ft")


def history(run):
    f = glob.glob(str(run / "wandb/wandb/offline-run-*/run-*.wandb"))
    rows = []
    if not f:
        return rows
    ds = datastore.DataStore()
    ds.open_for_scan(f[0])
    while (d := ds.scan_data()) is not None:
        r = pb.Record()
        r.ParseFromString(d)
        if r.WhichOneof("record_type") == "history":
            row = {}
            for i in r.history.item:
                try:
                    v = json.loads(i.value_json)
                except Exception:
                    continue
                if isinstance(v, (int, float)):
                    row[i.key or "/".join(i.nested_key)] = v
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "results/ft_diag"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for arm in ("ftmix", "ftclean", "ftadj"):
        runs = sorted(RF.glob(f"{arm}-*"), key=lambda p: p.stat().st_mtime)
        if not runs:
            continue
        run = runs[-1]
        log = (run / "train_stdout.log").read_text(errors="ignore")
        m = re.findall(r"\[FrankaDataset\] train: (\d+) episodes, (\d+) samples", log)
        cmd = (run / "cmd.sh").read_text()
        steps = int(re.search(r"--trainer.max_train_steps\s+(\d+)", cmd).group(1))
        dbs = int(re.search(r"per_device_batch_size\s+(\d+)", cmd).group(1))
        lr = re.search(r"learning_rate.base\s+(\S+)", cmd).group(1)
        H = history(run)
        keys = sorted({k for r in H for k in r})
        lossk = [k for k in keys if "loss" in k.lower()]
        with open(out / f"{arm}_history.jsonl", "w") as f:
            for r in H:
                f.write(json.dumps({k: r[k] for k in r if k in lossk or "step" in k.lower() or "lr" in k.lower()}) + "\n")
        eps, samp = (int(m[0][0]), int(m[0][1])) if m else (None, None)
        curve = {}
        for k in lossk:
            v = [r[k] for r in H if k in r]
            if len(v) >= 8:
                q = len(v) // 8
                curve[k] = {"first_8th": float(np.mean(v[:q])), "last_8th": float(np.mean(v[-q:])), "n": len(v)}
        summ[arm] = {"run": run.name, "steps": steps, "dbs": dbs, "lr": lr, "train_episodes": eps, "train_samples": samp,
                     "samples_seen": steps * dbs, "epochs": round(steps * dbs / samp, 3) if samp else None,
                     "loss_keys": lossk, "loss_curve": curve}
    # adjacent-sample exposure: ftmix mixes 4 roots; adj/clean root sizes are known from the single-root runs
    if all(k in summ for k in ("ftmix", "ftadj", "ftclean")):
        adj, cl, mix = summ["ftadj"]["train_samples"], summ["ftclean"]["train_samples"], summ["ftmix"]["train_samples"]
        share = adj / mix
        summ["budget"] = {
            "ftmix_adj_share_of_samples": round(share, 3),
            "ftmix_clean_share_of_samples": round(cl / mix, 3),
            "ftmix_adj_samples_seen_at_8k": int(8000 * 16 * share),
            "ftadj_step_matching_ftmix_adj_exposure": int(8000 * share),
            "ftadj_epochs_at": {s: round(s * 16 / adj, 2) for s in (2000, 4000, 8000, 16000)},
            "note": "ftmix ~ uniform over samples of the 4 roots (approximation: shares from single-root runs' sample counts)"}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
