"""Episode queue serving ToyBlocks dataset setups with controlled constraint perturbations (drop-in for
scripts/serve_episode_queue.py; same CLI plus --perturb ...).

Perturbations move EXISTING distractor blocks (blocks absent from the PDDL goal), so object appearance stays
in-distribution and only the geometry changes. Families (each one dial):
    none
    tower:H        stack H distractors (1-3) into a tower at the midpoint of the first pick -> first place
                   transport segment (trajectory steering: carry over / around it)
    adjacent:G     put a distractor beside the first pick target with a G-metre gap (tight grasp; side = the
                   target's +y or -y face, chosen by the episode seed)
    ontop          stack a distractor on the first pick target (requires relocation or abstention)
Every perturbed setup gets `perturb` metadata (moved blocks, poses) so analysis can recover it. Episodes where the
perturbation cannot be placed without overlapping other blocks are skipped (logged), never silently unperturbed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/behavior/ext/toyblocks/repo")
sys.path.insert(0, str(REPO / "scripts"))
from serve_episode_queue import (  # noqa: E402
    QueueHandler,
    QueueServer,
    dataset_fps,
    load_setups,
    parse_episode_indices_spec,
)

log = logging.getLogger("steer_queue")


def first_pnp(dataset: str, episode_index: int, init_frame: int) -> tuple[str, str] | None:
    """(pick block, place destination) of the first pick-and-place at/after init_frame, from the parquet rows."""
    cache = first_pnp.__dict__.setdefault("cache", {})
    if dataset not in cache:
        cols = ["episode_index", "frame_index", "action.high_level_action", "action.high_level_args"]
        cache[dataset] = pd.concat(pd.read_parquet(f, columns=cols)
                                   for f in sorted(Path(dataset, "data").rglob("*.parquet")))
    df = cache[dataset]
    e = df[(df.episode_index == episode_index) & (df.frame_index >= init_frame)]
    for act, args in zip(e["action.high_level_action"], e["action.high_level_args"]):
        if act.startswith("pnp") and args:
            a = json.loads(args)
            return a[1], a[2]
    return None


def goal_blocks(pddl_goal: str) -> set[str]:
    return set(re.findall(r"block_\w+", pddl_goal))


SPATIAL = ("next_to", "on_left", "on_right", "on_front", "on_back", "pick_obstructs", "place_obstructs",
           "push_obstructs", "reorient_obstructs", "rotate_obstructs")


def update_hl_state(state: str, support: dict[str, str]) -> str:
    """Rewrite the recorded symbolic state for blocks whose support changed: support[b] = 'workspace_table' or a
    block name. Updates on / on_table / clear and drops geometric facts that mention a moved block (FF must not
    plan from stale ones)."""
    facts = [f.strip() for f in state.splitlines() if f.strip()]
    moved = set(support)
    out = []
    old_support = {}
    for f in facts:
        t = f.strip("()").split()
        if t[0] in ("on", "on_table") and t[1] in moved:
            old_support[t[1]] = t[2]
            continue
        if t[0] in SPATIAL and any(x in moved for x in t[1:]):
            continue
        if t[0] == "clear" and (t[1] in support.values()):
            continue  # now covered
        out.append(f)
    for b, sup in support.items():
        out.append(f"(on_table {b} workspace_table)" if sup == "workspace_table" else f"(on {b} {sup})")
    tops = set(moved) - set(support.values())
    for b in tops:
        if f"(clear {b})" not in out:
            out.append(f"(clear {b})")
    for b, sup in old_support.items():  # whatever a moved block used to sit on is now clear
        if sup != "workspace_table" and sup not in support.values() and f"(clear {sup})" not in out:
            out.append(f"(clear {sup})")
    return "\n".join(out)


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def perturb(setup: dict, spec: str, rng: random.Random, permission: str = "movable") -> dict | None:
    if spec == "none":
        return setup
    s = json.loads(json.dumps(setup))  # deep copy
    objs = s["objects"]
    side = float(s["cube_scale"])
    on_table = [n for n, o in objs.items() if o["position"][2] > 0 and abs(o["position"][2] - min(
        p["position"][2] for p in objs.values() if p["position"][2] > 0)) < 1e-3]
    table_z = min(objs[n]["position"][2] for n in on_table) - side / 2
    pnp = first_pnp(s["source_dataset_path"], s["episode_index"], s.get("init_frame_index", 0))
    if pnp is None:
        return None
    pick, dest = pnp
    used = goal_blocks(s["pddl_goal"]) | {pick, dest}
    free = [n for n in objs if n not in used and objs[n]["position"][2] > 0]
    rng.shuffle(free)
    P = {n: np.array(o["position"]) for n, o in objs.items()}
    fam, _, arg = spec.partition(":")
    moved: dict[str, list[float]] = {}
    supports: dict[str, str] = {}

    def clear_of(xy, ignore, min_d=None):
        min_d = min_d if min_d is not None else side * 1.15
        return all(np.linalg.norm(P[n][:2] - xy) >= min_d for n in objs
                   if n not in ignore and P[n][2] > 0)

    if fam == "tower":
        H = int(arg or 1)
        if len(free) < H:
            return None
        if dest == "workspace_table":
            return None  # place-on-table: destination pose not known from the setup; skip
        mid = (P[pick][:2] + P[dest][:2]) / 2
        if np.linalg.norm(P[pick][:2] - P[dest][:2]) < 3.5 * side:
            return None  # too short a transport for an obstacle in between
        tower = free[:H]
        if not clear_of(mid, set(tower)):
            return None
        for k, n in enumerate(tower):
            moved[n] = [float(mid[0]), float(mid[1]), float(table_z + side * (k + 0.5))]
            supports[n] = "workspace_table" if k == 0 else tower[k - 1]
    elif fam == "adjacent":
        gap = float(arg or 0.01)
        if not free:
            return None
        n = free[0]
        sgn = rng.choice([-1.0, 1.0])
        xy = P[pick][:2] + np.array([0.0, sgn * (side + gap)])
        if not clear_of(xy, {n, pick}):
            return None
        q = objs[pick]["quaternion"]
        moved[n] = [float(xy[0]), float(xy[1]), float(P[pick][2])]
        objs[n]["quaternion"] = q  # face-aligned with the target so the gap is uniform
        if P[pick][2] < table_z + side:  # target on the table -> the neighbour is on the table too
            supports[n] = "workspace_table"
        else:
            return None  # target sits on a block: a floating neighbour is not placeable
    elif fam == "ontop":
        if not free:
            return None
        n = free[0]
        moved[n] = [float(P[pick][0]), float(P[pick][1]), float(P[pick][2] + side)]
        objs[n]["quaternion"] = objs[pick]["quaternion"]
        supports[n] = pick
    else:
        raise ValueError(spec)
    for n, p in moved.items():
        objs[n]["position"] = p
    s["high_level_state"] = update_hl_state(s["high_level_state"], supports)
    if permission == "protected":
        # The planner never learns about protected blocks: they are removed from its objects and facts, and the
        # blocks under them are NOT clear (so an on-top blocker makes the target unpickable -> FF finds no plan).
        ex = set(supports)
        keep = []
        for f in s["high_level_state"].splitlines():
            t = f.strip().strip("()").split()
            if not t or any(x in ex for x in t[1:]):
                continue
            if t[0] == "clear" and t[1] in supports.values():
                continue
            keep.append(f.strip())
        s["oracle_exclude"] = sorted(ex)
        s["oracle_high_level_state"] = "\n".join(keep)
    s["perturb"] = {"spec": spec, "pick": pick, "dest": dest, "moved": moved, "supports": supports,
                    "permission": permission}
    # The recorded symbolic state no longer matches; the oracle reconstructs PDDL from the sim (reconstruct_pddl).
    s["episode_id"] = f"{s['episode_id']}__{spec.replace(':', '')}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--episode-indices", default=None)
    ap.add_argument("--allow-duplicate-episodes", action="store_true")
    ap.add_argument("--init-after-hl-action", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--perturb", default="none")
    ap.add_argument("--perturb-seed", type=int, default=0)
    ap.add_argument("--permission", default="movable", choices=["movable", "protected"],
                    help="protected: moved blocks are hidden from the oracle planner (it can never move them)")
    ap.add_argument("--dump", default="", help="write the served setups (json lines) here and exit if --dry")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    idx = parse_episode_indices_spec(a.episode_indices, allow_duplicates=a.allow_duplicate_episodes) \
        if a.episode_indices else None
    setups = load_setups(a.dataset_path, limit=a.limit, episode_indices=idx,
                         allow_duplicate_episodes=a.allow_duplicate_episodes,
                         init_after_hl_action=(a.init_after_hl_action or "").strip() or None)
    out, skipped = [], []
    for s in setups:
        p = perturb(s, a.perturb, random.Random(a.perturb_seed * 100003 + int(s["episode_index"])), a.permission)
        (out if p is not None else skipped).append(p if p is not None else s["episode_index"])
    log.info("perturb=%s: %d served, %d skipped (cannot place): %s", a.perturb, len(out), len(skipped), skipped)
    if a.dump:
        with open(a.dump, "w") as f:
            for s in out:
                f.write(json.dumps({k: s.get(k) for k in ("episode_index", "episode_id", "perturb",
                                                          "oracle_exclude", "high_level_state")}) + "\n")
    if a.dry or not out:
        return
    fps = dataset_fps(a.dataset_path)
    srv = QueueServer((a.bind, a.port), QueueHandler, out,
                      expert_seconds_max=max(s["expert_episode_length"] for s in out) / fps)
    srv.serve_forever()


if __name__ == "__main__":
    main()
