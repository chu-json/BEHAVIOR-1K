"""Audit 2b: does each FT demo start from the intended scene? Frame-0 pose of every live block in the demo vs the
source Val episode's frame-0 pose (blocks the perturbation moved are compared with the served spec instead).
Also: final orientation of every goal ori_of block vs the Val episode's own final pose (angle; > 45 deg = flip).
Reports per demo: max xy / z deviation of unmoved blocks, symbolic (on/on_table/ori_of) facts that differ from the
served high_level_state, and whether stacks survived.
Usage: ft_audit_init.py --audit audit.json --served served.jsonl --roots-from-audit --out init.json
"""
import argparse, json, numpy as np, pyarrow.dataset as ds, os, collections, re
TB = "/home/behavior/ext/toyblocks"; V = f"{TB}/data/toyblocks-data/Easy/Val/Easy_Val_1k"
ap = argparse.ArgumentParser(); ap.add_argument("--audit", required=True); ap.add_argument("--served", required=True)
ap.add_argument("--out", required=True); a = ap.parse_args()
aud = json.load(open(a.audit)); fam = aud["summary"]["family"]
served = {json.loads(l)["episode_index"]: json.loads(l) for l in open(a.served)}
vd = ds.dataset(V + "/data", format="parquet")
pc = [c for c in vd.schema.names if c.startswith("observation.state.object_pose.block_")]
v0 = vd.to_table(columns=["episode_index"] + pc, filter=ds.field("frame_index") == 0).to_pandas().set_index("episode_index")
facts = lambda s: {l for l in s.split("\n") if l.startswith(("(on ", "(on_table", "(ori_of"))}
rows = []
by_root = collections.defaultdict(list)
for r in aud["rows"]:
    by_root[r["root"]].append(r)
for root, rs in by_root.items():
    rp = root if root.startswith("/") else f"{TB}/spec/{fam}/{root}"
    d = ds.dataset(rp + "/data", format="parquet")
    f0 = d.to_table(columns=["episode_index", "observation.state.high_level_state"] + pc,
                    filter=ds.field("frame_index") == 0).to_pandas().set_index("episode_index")
    for r in rs:
        e, s = r["ep"], r["src_ep"]
        spec = served.get(s, {}); moved = (spec.get("perturb") or {}).get("moved", {})
        dxy, dz, worst = 0.0, 0.0, None
        for c in pc:
            b = c.split("pose.")[1]
            pf, pv = np.array(f0.loc[e, c][:3]), np.array(v0.loc[s, c][:3])
            if np.isnan(pf[0]) or np.isnan(pv[0]) or b in moved:
                continue
            xy, z = float(np.linalg.norm(pf[:2] - pv[:2])), float(abs(pf[2] - pv[2]))
            if max(xy, z) > max(dxy, dz):
                worst = b
            dxy, dz = max(dxy, xy), max(dz, z)
        fs, fe = facts(f0.loc[e, "observation.state.high_level_state"]), facts(spec.get("high_level_state", ""))
        # final goal-block orientation vs Val's successful episode on the same scene
        cols_q = ["frame_index", "pddl_goal"] + pc
        fe_t = d.to_table(columns=cols_q, filter=ds.field("episode_index") == e).to_pandas().sort_values("frame_index")
        ve_t = vd.to_table(columns=cols_q, filter=ds.field("episode_index") == s).to_pandas().sort_values("frame_index")
        ori_ang = {}
        for b, o in re.findall(r"\(ori_of (\w+) (o\d+)\)", fe_t.pddl_goal.iloc[0]):
            c = f"observation.state.object_pose.{b}"
            q1, q2 = np.array(fe_t[c].iloc[-1][3:]), np.array(ve_t[c].iloc[-1][3:])
            ori_ang[b] = round(float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2))))))), 1)
        rows.append({"ep": e, "final_goal_ori_angle_vs_val": ori_ang,
                     "final_ori_flip": any(v > 45 for v in ori_ang.values()), "src_ep": s, "max_dxy_unmoved": round(dxy, 4), "max_dz_unmoved": round(dz, 4),
                     "worst_block": worst, "facts_missing": sorted(fe - fs), "facts_extra": sorted(fs - fe),
                     "stacks_spec": sum(x.startswith("(on ") for x in fe), "stacks_demo": sum(x.startswith("(on ") for x in fs)})
n = len(rows)
S = {"family": fam, "demos": n,
     "unmoved_dxy_gt_1cm": sum(r["max_dxy_unmoved"] > 0.01 for r in rows),
     "unmoved_dz_gt_1cm": sum(r["max_dz_unmoved"] > 0.01 for r in rows),
     "symbolic_mismatch": sum(bool(r["facts_missing"] or r["facts_extra"]) for r in rows),
     "final_ori_flip": sum(r["final_ori_flip"] for r in rows),
     "lost_stacks": sum(r["stacks_demo"] < r["stacks_spec"] for r in rows),
     "unique_sources_symbolic_mismatch": len({r["src_ep"] for r in rows if r["facts_missing"] or r["facts_extra"]}),
     "dxy_quantiles_cm": np.round(np.quantile([r["max_dxy_unmoved"] for r in rows], [.5, .9, 1]) * 100, 2).tolist(),
     "dz_quantiles_cm": np.round(np.quantile([r["max_dz_unmoved"] for r in rows], [.5, .9, 1]) * 100, 2).tolist()}
json.dump({"summary": S, "rows": rows}, open(a.out, "w"), indent=1)
print(json.dumps(S, indent=1))
for r in rows[:4]:
    if r["facts_missing"]: print(r["src_ep"], "missing", r["facts_missing"][:5], "extra", r["facts_extra"][:5])
