"""Audit FT expert datasets before training (2026-12-16).

Per demo:
  * knock replay: ToyBlocks eval's _CollisionMonitor rule (run_eval.py:162-480) on the recorded object poses:
    a block that is not the current HL step's target and moved > 2 cm or > 15 deg from its reference pose
    (pose at episode start, or when it last stopped being a target). Target = the HL action's moved block
    (high_level_args[1]); the eval uses the oracle HL command's block, the same thing.
  * provenance: source_problem tamper_NNNNN -> tamper_failures.json failures[N] -> source Val episode index.
  * geometry: frame-0 pose of every block the perturbation moved vs the served spec; for adjacent, the gap
    between pick target and neighbour at frame 0 and when the expert's gripper reaches the pick target;
    HL ordering (first pick == served pick? perturbation block moved before the pick?).
Output: JSON with one row per demo + family summaries; --keep writes the list of clean (no knock) episodes.

Usage: ft_audit.py --family NAME [--roots ROOT ...] --out audit_NAME.json
       (default roots: $TB/spec/NAME/datasets_s*/problem_*/blocks_success)
"""
import argparse, glob, json, math, os
import numpy as np
import pyarrow.dataset as ds

TB = "/home/behavior/ext/toyblocks"
POS_TOL, ROT_TOL = 0.02, math.radians(15.0)
EVAL_IDS = set(range(0, 200))  # every Val id any steering/eval run has used or may use (0-119 dev, 120-199 holdout)


def quat_angle(q1, q2):
    d = np.abs(np.sum(q1 * q2, -1)).clip(max=1.0)
    return 2 * np.arccos(d)


def yaw_of(q):  # (w, x, y, z)
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def square_gap(pa, qa, pb, side):
    """Face gap between two equal cubes, measured in a's frame (valid when roughly aligned)."""
    d = np.asarray(pb[:2]) - np.asarray(pa[:2])
    c, s = math.cos(-yaw_of(qa)), math.sin(-yaw_of(qa))
    loc = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    return float(np.max(np.abs(loc)) - side)


def load(root_glob_list):
    cols_base = ["episode_index", "frame_index", "source_problem", "action.high_level_action",
                 "action.high_level_args", "action.low_level_action", "observation.state.cube_scale",
                 "robot.poses.left_inner_finger", "robot.poses.right_inner_finger"]
    out = []
    for root in root_glob_list:
        d = ds.dataset(os.path.join(root, "data"), format="parquet")
        pose_cols = [c for c in d.schema.names if c.startswith("observation.state.object_pose.block_")]
        df = d.to_table(columns=cols_base + pose_cols).to_pandas()
        for ep, g in df.groupby("episode_index"):
            out.append((root, int(ep), g.sort_values("frame_index"), pose_cols))
    return out


def replay(g, pose_cols):
    names = [c.split("object_pose.")[1] for c in pose_cols]
    P = np.stack([np.stack(g[c].to_numpy()) for c in pose_cols], 1)  # [T, B, 7]
    live = ~np.isnan(P[0, :, 0])
    hl = g["action.high_level_action"].to_numpy()
    args = [json.loads(a) if a else [] for a in g["action.high_level_args"].to_numpy()]
    ll = g["action.low_level_action"].to_numpy()
    tgt_idx = np.full(len(g), -1)
    cur = -1
    for t, a in enumerate(args):
        if len(a) >= 2 and a[1] in names:
            cur = names.index(a[1])
        elif hl[t] in ("done",):
            cur = -1
        tgt_idx[t] = cur
    ref = P[0].copy()
    knocks, moved_set = [], set()
    for t in range(len(g)):
        if tgt_idx[t] >= 0:
            ref[tgt_idx[t]] = P[t, tgt_idx[t]]
        dpos = np.linalg.norm(P[t, :, :3] - ref[:, :3], axis=-1)
        drot = quat_angle(P[t, :, 3:], ref[:, 3:])
        m = ((dpos > POS_TOL) | (drot > ROT_TOL)) & live
        if tgt_idx[t] >= 0:
            m[tgt_idx[t]] = False
        for b in np.nonzero(m)[0]:
            if names[b] not in moved_set:
                moved_set.add(names[b])
                knocks.append({"t": t, "block": names[b], "dpos": round(float(dpos[b]), 4),
                               "drot_deg": round(math.degrees(float(drot[b])), 1), "hl": str(hl[t]),
                               "hl_target": names[tgt_idx[t]] if tgt_idx[t] >= 0 else None, "ll": str(ll[t])})
    # HL step sequence (target per contiguous HL action)
    steps = []
    for t in range(len(g)):
        if hl[t] in ("", "init", "done"):
            continue
        key = (str(hl[t]), names[tgt_idx[t]] if tgt_idx[t] >= 0 else None)
        if not steps or steps[-1][:2] != key:
            steps.append((key[0], key[1], t))
    return names, P, live, knocks, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--roots", nargs="*")
    ap.add_argument("--served", help="served jsonl of the family (spec of each source episode)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fam_dir = f"{TB}/spec/{a.family}"
    roots = a.roots or sorted(glob.glob(f"{fam_dir}/datasets_s*/problem_*/blocks_success"))
    fails = json.load(open(f"{fam_dir}/tamper/unknown_problem/tamper_failures.json"))["failures"]
    served = {}
    if a.served:
        for l in open(a.served):
            r = json.loads(l)
            served[r["episode_index"]] = r
    rows = []
    for root, ep, g, pose_cols in load(roots):
        sp = str(g["source_problem"].iloc[0])
        inst = int(sp.split("_")[-1]) if sp.startswith("tamper_") else None
        src = fails[inst] if inst is not None and inst < len(fails) else {}
        src_ep = src.get("episode_index")
        names, P, live, knocks, steps = replay(g, pose_cols)
        side = float(g["observation.state.cube_scale"].iloc[0])
        row = {"root": root.replace(fam_dir + "/", ""), "ep": ep, "tamper": sp, "src_ep": src_ep,
               "src_id": src.get("episode_id"), "T": len(g), "side": round(side, 4), "n_live": int(live.sum()),
               "knocks": knocks, "steps": [s[:2] for s in steps],
               "first_pose_hash": hash(tuple(np.round(P[0][live][:, :3], 3).ravel().tolist()))}
        spec = (served.get(src_ep) or {}).get("perturb") or {}
        if spec:
            pick, moved = spec.get("pick"), spec.get("moved", {})
            row["spec_pick"] = pick
            row["first_step_target"] = steps[0][1] if steps else None
            err = {}
            for b, xyz in moved.items():
                if b in names and live[names.index(b)]:
                    p0 = P[0, names.index(b), :3]
                    err[b] = {"dxy": round(float(np.linalg.norm(p0[:2] - np.array(xyz[:2]))), 4),
                              "z_rec": round(float(p0[2]), 4), "z_spec": round(float(xyz[2]), 4)}
                else:
                    err[b] = "missing"
            row["moved_err"] = err
            tg = [s for s in steps if s[1] == pick]
            row["pick_step_index"] = steps.index(tg[0]) if tg else None
            row["moved_before_pick"] = sorted({s[1] for s in steps[: row["pick_step_index"] or 0]} & set(moved))
            if spec.get("spec", "").startswith("adjacent") and pick in names:
                ip = names.index(pick)
                nb = [b for b in moved if b in names]
                if nb:
                    ib = names.index(nb[0])
                    row["gap0"] = round(square_gap(P[0, ip, :3], P[0, ip, 3:], P[0, ib, :3], side), 4)
                    # frame when the expert starts the grasp of the pick target
                    tt = [t for t in range(len(g)) if g["action.low_level_action"].iloc[t] == "grasp_traj"
                          and json.loads(g["action.high_level_args"].iloc[t] or "[]")[1:2] == [pick]]
                    if tt:
                        t1 = tt[0]
                        row["gap_at_pick"] = round(square_gap(P[t1, ip, :3], P[t1, ip, 3:], P[t1, ib, :3], side), 4)
        rows.append(row)
    S = summarize(a.family, rows)
    json.dump({"summary": S, "rows": rows}, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


def summarize(fam, rows):
    n = len(rows)
    kn = [r for r in rows if r["knocks"]]
    srcs = sorted({r["src_ep"] for r in rows if r["src_ep"] is not None})
    S = {"family": fam, "demos": n, "demos_with_knock": len(kn), "knock_rate": round(len(kn) / max(n, 1), 3),
         "unique_source_episodes": len(srcs), "src_min": min(srcs) if srcs else None,
         "src_max": max(srcs) if srcs else None, "src_overlap_with_0_199": sorted(set(srcs) & EVAL_IDS),
         "unknown_source": sum(r["src_ep"] is None for r in rows),
         "clean_demos": n - len(kn),
         "unique_sources_with_clean_demo": len({r["src_ep"] for r in rows if not r["knocks"]}),
         "duplicate_initial_layouts_across_sources": 0}
    by_hash = {}
    for r in rows:
        by_hash.setdefault(r["first_pose_hash"], set()).add(r["src_ep"])
    S["duplicate_initial_layouts_across_sources"] = sum(len(v) > 1 for v in by_hash.values())
    if kn:
        S["knock_hl"] = _count(k["hl"] for r in kn for k in r["knocks"][:1])
        S["knock_ll"] = _count(k["ll"] for r in kn for k in r["knocks"][:1])
        S["knock_first_t"] = sorted(r["knocks"][0]["t"] for r in kn)[:30]
        S["knock_dpos_cm_median"] = round(float(np.median([r["knocks"][0]["dpos"] for r in kn])) * 100, 2)
    sp = [r for r in rows if "spec_pick" in r]
    if sp:
        S["first_step_is_spec_pick"] = sum(r["first_step_target"] == r["spec_pick"] for r in sp)
        S["pick_never_moved"] = sum(r["pick_step_index"] is None for r in sp)
        S["perturb_block_moved_before_pick"] = sum(bool(r["moved_before_pick"]) for r in sp)
        errs = [e["dxy"] for r in sp for e in r["moved_err"].values() if isinstance(e, dict)]
        S["moved_block_xy_err_cm"] = {"median": round(float(np.median(errs)) * 100, 2),
                                      "max": round(float(np.max(errs)) * 100, 2)} if errs else None
        S["moved_block_missing"] = sum(e == "missing" for r in sp for e in r["moved_err"].values())
        S["spec_rows"] = len(sp)
    g0 = [r["gap0"] for r in rows if "gap0" in r]
    if g0:
        gp = [r["gap_at_pick"] for r in rows if "gap_at_pick" in r]
        S["adj_gap0_mm"] = {"median": round(float(np.median(g0)) * 1000, 1), "p10": round(float(np.percentile(g0, 10)) * 1000, 1),
                            "p90": round(float(np.percentile(g0, 90)) * 1000, 1)}
        if gp:
            S["adj_gap_at_pick_mm"] = {"n": len(gp), "median": round(float(np.median(gp)) * 1000, 1),
                                       "p10": round(float(np.percentile(gp, 10)) * 1000, 1),
                                       "p90": round(float(np.percentile(gp, 90)) * 1000, 1),
                                       "gt_15mm": sum(x > 0.015 for x in gp)}
    return S


def _count(it):
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    main()
