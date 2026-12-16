"""Build the training drop list from audit JSONs (ft_audit.py run on each family's merged_rgb root).

Drop a demo when (1) its source Val episode is not in splits/final_holdout.json:ft_allowed_episodes
(eval-touched or hold-out problem), or (2) it violates the eval no-knock rule, or (3) --adj-max-gap-mm is set and an
adjacent demo's neighbour gap at the pick exceeds it (perturbation lost), or (4) its source episode is unknown, (5) a goal block ends > 45 deg from Val's own final pose (--inits).
Usage: ft_droplist.py --audits A.json ... --out droplist.json [--adj-max-gap-mm 15]
"""
import argparse, json, collections

SPLIT = "/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/splits/final_holdout.json"
TB = "/home/behavior/ext/toyblocks"

ap = argparse.ArgumentParser()
ap.add_argument("--audits", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--adj-max-gap-mm", type=float, default=None)
ap.add_argument("--inits", nargs="*", default=[], help="ft_audit_init.py outputs (same order/families as --audits)")
a = ap.parse_args()
allowed = set(json.load(open(SPLIT))["ft_allowed_episodes"])
drop, report = collections.defaultdict(dict), {}
flip = {}
for f in a.inits:
    di = json.load(open(f))
    flip[di["summary"]["family"]] = {r["ep"] for r in di["rows"] if r["final_ori_flip"]}
for f in a.audits:
    d = json.load(open(f))
    fam = d["summary"]["family"]
    why = collections.Counter()
    kept_src, kept = set(), 0
    for r in d["rows"]:
        root = f"{TB}/spec/{fam}/{r['root']}".rstrip("/") if not r["root"].startswith("/") else r["root"]
        reasons = []
        if r["src_ep"] is None:
            reasons.append("unknown_source")
        elif r["src_ep"] not in allowed:
            reasons.append("excluded_problem")
        if r["knocks"]:
            reasons.append("knock")
        if r["ep"] in flip.get(fam, set()):
            reasons.append("final_orientation_flip")
        if a.adj_max_gap_mm is not None and "gap_at_pick" in r and r["gap_at_pick"] * 1000 > a.adj_max_gap_mm:
            reasons.append("adj_gap_lost")
        drop.setdefault(root, {})
        if reasons:
            drop[root][str(r["ep"])] = r["tamper"]
            for x in reasons:
                why[x] += 1
        else:
            kept += 1
            kept_src.add(r["src_ep"])
    report[fam] = {"demos": len(d["rows"]), "kept": kept, "kept_unique_sources": len(kept_src),
                   "dropped": len(d["rows"]) - kept, "reasons": dict(why)}
json.dump({"drop": drop, "report": report, "split": SPLIT}, open(a.out, "w"), indent=1)
print(json.dumps(report, indent=1))
