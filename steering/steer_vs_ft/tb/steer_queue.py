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
    reach:D        move the first pick TARGET D metres nearer the robot than any block in the dataset
                   (x = PICK_X_MIN - D; the released data samples blocks in x [0.387, 0.648]). The scene stays
                   reachable and in the front camera's view, but the pick position has no training support.
                   Unlike the other families this moves a goal block, not a distractor.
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


PICK_X_MIN = 0.387  # min x of any live block over Easy_Val_1k episodes 0-999 (measured 2026-12-15)
LIVE_Z = -0.3  # parked (absent) blocks sit far below the table; tables vary in height per episode


def _rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def footprint_yaw(q) -> float:
    """yaw (mod 90 deg) of a cube's square footprint on the table, for any face-up orientation."""
    R = _rotmat(q)
    k = int(np.argmin(np.abs(R[2, :])))  # most horizontal body axis
    return math.atan2(R[1, k], R[0, k]) % (math.pi / 2)


def obb_gap(c1, y1, c2, y2, half) -> float:
    """2D separating distance between two equal squares (half-size `half`, yaws y1/y2); < 0 means overlap."""
    best = -np.inf
    d = np.asarray(c2, float) - np.asarray(c1, float)
    for yaw in (y1, y1 + math.pi / 2, y2, y2 + math.pi / 2):
        ax = np.array([math.cos(yaw), math.sin(yaw)])
        r1 = half * (abs(math.cos(yaw - y1)) + abs(math.sin(yaw - y1)))
        r2 = half * (abs(math.cos(yaw - y2)) + abs(math.sin(yaw - y2)))
        best = max(best, abs(d @ ax) - r1 - r2)
    return best


def validate(s: dict, side: float | None = None) -> list[str]:
    """Geometric sanity of a setup: no two blocks at the same level overlap, every raised block has a support."""
    side = side or float(s["cube_scale"])
    objs = {n: o for n, o in s["objects"].items() if o["position"][2] > LIVE_Z}
    P = {n: np.array(o["position"], float) for n, o in objs.items()}
    Y = {n: footprint_yaw(o["quaternion"]) for n, o in objs.items()}
    zmin = min(p[2] for p in P.values())
    bad = []
    names = sorted(objs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs(P[a][2] - P[b][2]) < 0.5 * side and obb_gap(P[a][:2], Y[a], P[b][:2], Y[b], side / 2) < -1e-3:
                bad.append(f"overlap {a}/{b}")
        if P[a][2] > zmin + 0.5 * side:
            if not any(abs(P[a][2] - P[b][2] - side) < 0.3 * side and np.linalg.norm(P[a][:2] - P[b][:2]) < 0.5 * side
                       for b in names if b != a):
                bad.append(f"unsupported {a}")
    return bad


def perturb(setup: dict, spec: str, rng: random.Random, permission: str = "movable") -> dict | None:
    if spec == "none":
        return setup
    s = json.loads(json.dumps(setup))  # deep copy
    objs = s["objects"]
    side = float(s["cube_scale"])
    live = [n for n, o in objs.items() if o["position"][2] > LIVE_Z]
    P = {n: np.array(objs[n]["position"], float) for n in live}
    Y = {n: footprint_yaw(objs[n]["quaternion"]) for n in live}
    table_z = min(P[n][2] for n in live) - side / 2
    pnp = first_pnp(s["source_dataset_path"], s["episode_index"], s.get("init_frame_index", 0))
    if pnp is None:
        return None
    pick, dest = pnp
    # a block with something on it cannot be moved without leaving its load floating
    loaded = {b for b in live for a in live if a != b and abs(P[a][2] - P[b][2] - side) < 0.3 * side
              and np.linalg.norm(P[a][:2] - P[b][:2]) < 0.5 * side}
    used = goal_blocks(s["pddl_goal"]) | {pick, dest}
    free = [n for n in live if n not in used and n not in loaded]
    rng.shuffle(free)
    fam, _, arg = spec.partition(":")
    moved: dict[str, list[float]] = {}
    supports: dict[str, str] = {}

    def clear_of(xy, yaw, z, ignore, margin=0.01):
        """footprint at (xy, yaw) is >= margin from every other block at the same level"""
        return all(obb_gap(xy, yaw, P[n][:2], Y[n], side / 2) >= margin for n in live
                   if n not in ignore and abs(P[n][2] - z) < 0.75 * side)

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
        yaw = rng.uniform(0, math.pi / 2)
        if not clear_of(mid, yaw, table_z + side / 2, set(tower), margin=0.015):
            return None
        for k, n in enumerate(tower):
            moved[n] = [float(mid[0]), float(mid[1]), float(table_z + side * (k + 0.5) + 0.001 * (k + 1))]
            objs[n]["quaternion"] = _yaw_quat(yaw)  # upright, aligned -> a stable stack
            supports[n] = "workspace_table" if k == 0 else tower[k - 1]
    elif fam == "adjacent":
        gap = float(arg or 0.01)
        if not free:
            return None
        if P[pick][2] > table_z + side:
            return None  # target sits on a block: a floating neighbour is not placeable
        n = free[0]
        dirs = [Y[pick] + k * math.pi / 2 for k in range(4)]  # the target's face normals
        rng.shuffle(dirs)
        for phi in dirs:
            xy = P[pick][:2] + (side + gap) * np.array([math.cos(phi), math.sin(phi)])
            if clear_of(xy, Y[pick], P[pick][2], {n, pick}) and \
                    obb_gap(xy, Y[pick], P[pick][:2], Y[pick], side / 2) > 0.5 * gap:
                break
        else:
            return None
        moved[n] = [float(xy[0]), float(xy[1]), float(P[pick][2] + 0.0005)]
        objs[n]["quaternion"] = objs[pick]["quaternion"]  # same footprint yaw -> uniform gap along the face
        supports[n] = "workspace_table"
    elif fam == "ontop":
        if not free:
            return None
        n = free[0]
        moved[n] = [float(P[pick][0]), float(P[pick][1]), float(P[pick][2] + side + 0.001)]
        objs[n]["quaternion"] = objs[pick]["quaternion"]
        supports[n] = pick
    elif fam == "reach":
        D = float(arg or 0.05)
        if P[pick][2] > table_z + side or pick in loaded:
            return None  # only a table-level target with nothing on it can be moved
        xy = np.array([PICK_X_MIN - D, P[pick][1]])
        if not clear_of(xy, Y[pick], P[pick][2], {pick}, margin=0.015):
            return None
        if dest != "workspace_table" and dest in P and np.linalg.norm(P[dest][:2] - xy) < 2.5 * side:
            return None
        moved[pick] = [float(xy[0]), float(xy[1]), float(P[pick][2])]
        supports[pick] = "workspace_table"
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
        if p is not None and p is not s and validate(p):
            log.warning("ep %s rejected after perturbation: %s", s["episode_index"], validate(p))
            p = None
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
