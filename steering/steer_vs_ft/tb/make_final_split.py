"""Freeze the untouched final split + the FT training exclusions (2026-12-16, before any FT training).

Val (Easy_Val_1k) = 100 generator problems x 10 layouts (same goal + blocks within a problem).
  * eval-touched problems: every problem containing an episode served by ANY run in runs/*/served.jsonl
    (steering dev uses 0-119; tower runs reached 0-238) -> excluded from FT training.
  * final hold-out: (a) problems with episodes in 120-199 that no run ever served and that share no problem with
    training sources, plus (b) problems drawn at random (seed 0) from the untouched FT source pool, stratified so
    that >= 3 reach:0.14-serving and >= 3 adjacent:0.005-serving problems are held out (servability is a property of
    the problem: all 10 layouts serve or none do). Tower:3 is NOT held out: only 4 untouched problems serve it and
    the tower FT data is already tiny (22 scenes); final tower claims rest on dev scenes + Easy_Test (secondary, has
    held-out block identities).
    Their episodes are excluded from FT training and must not be used for steering development either:
    one final evaluation of every arm, at the end.
Writes splits/final_holdout.json.
"""
import glob, json, random, collections
TB = "/home/behavior/ext/toyblocks"
sp = {int(k): v for k, v in json.load(open(f"{TB}/spec/audit/val_source_problem.json"))["sp"].items()}
served = collections.defaultdict(set)
for f in glob.glob(f"{TB}/runs/*/served.jsonl"):
    for l in open(f):
        served[json.loads(l)["episode_index"]].add(f.split("/")[-2])
touched_eps = set(served) | set(range(0, 120))          # dev range counts as touched even where nothing served
touched_probs = {sp[e] for e in touched_eps}
probs_by = collections.defaultdict(list)
for e, p in sp.items():
    probs_by[p].append(e)
ft_pool_probs = sorted({sp[e] for e in range(200, 1000)} - touched_probs)
def serving(f):
    return {sp[json.loads(l)["episode_index"]] for l in open(f"{TB}/spec/{f}")} - touched_probs
reach_p, adj_p = serving("reach14_served.jsonl"), serving("served_adjacent_0.005.jsonl")
rng = random.Random(0)
both = sorted(reach_p & adj_p); rng.shuffle(both)
reserved = []
for p in both + sorted(reach_p | adj_p, key=lambda _: rng.random()):
    if len(set(reserved) & reach_p) >= 3 and len(set(reserved) & adj_p) >= 3:
        break
    need_r, need_a = len(set(reserved) & reach_p) < 3, len(set(reserved) & adj_p) < 3
    if p not in reserved and ((need_r and p in reach_p) or (need_a and p in adj_p)):
        reserved.append(p)
reserved = sorted(reserved)
print("reach-serving untouched", len(reach_p), "adj-serving", len(adj_p), "both", len(reach_p & adj_p),
      "reserved", len(reserved), "reach", len(set(reserved) & reach_p), "adj", len(set(reserved) & adj_p))
hold_a = sorted({sp[e] for e in range(120, 200)} - touched_probs - {sp[e] for e in range(200, 1000)})
hold_probs = sorted(set(hold_a) | set(reserved))
hold_eps = sorted(e for p in hold_probs for e in probs_by[p])
excluded_from_ft = sorted(touched_probs | set(hold_probs))
out = {
    "created": "2026-12-16", "dataset": "Easy/Val/Easy_Val_1k",
    "touched_eps_ge_120": sorted(e for e in served if e >= 120),
    "touched_problems": sorted(touched_probs),
    "holdout_problems_from_120_199": hold_a, "holdout_problems_reserved_from_ft_pool": reserved,
    "holdout_episodes": hold_eps, "n_holdout_episodes": len(hold_eps),
    "ft_excluded_problems": excluded_from_ft,
    "holdout_reach_eps": sorted(e for e in hold_eps if sp[e] in reach_p), "holdout_adj_eps": sorted(e for e in hold_eps if sp[e] in adj_p),
    "ft_allowed_episode_range": "200-999 minus episodes of ft_excluded_problems",
    "ft_allowed_episodes": sorted(e for e in range(200, 1000) if sp[e] not in set(excluded_from_ft)),
}
json.dump(out, open("/home/behavior/BEHAVIOR-1K/steering/steer_vs_ft/splits/final_holdout.json", "w"), indent=1)
print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})
print("holdout eps:", hold_eps[:12], "...", hold_eps[-5:])
