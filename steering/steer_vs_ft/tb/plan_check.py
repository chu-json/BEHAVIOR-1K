"""Offline symbolic check of perturbed setups: run FF on exactly the problem the patched oracle would build
(eval_steer._patch_oracle semantics) and report feasibility / plan under each permission. No Isaac needed.

  .venv/bin/python plan_check.py --dataset-path ... --episode-indices 0-29 --perturb ontop --permission protected
"""
import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import steer_queue as sq  # noqa: E402
from toyblocks.eval.oracle.problem_reconstruction import build_problem_from_recorded_state  # noqa: E402
from toyblocks.eval.oracle.problem_reconstruction import filter_block_names, parse_block_subtypes  # noqa: E402
from toyblocks.vecgen.symbolic.ff import default_ff_binary  # noqa: E402
import toyblocks  # noqa: E402

DOMAIN = Path(toyblocks.__file__).resolve().parent / "tamp" / "blocks" / "domain.pddl"


def oracle_problem(s):
    ex = set(s.get("oracle_exclude") or [])
    objs = {k: v for k, v in (s.get("objects") or {}).items() if k not in ex}
    hls = s.get("oracle_high_level_state") if ex else s["high_level_state"]
    return build_problem_from_recorded_state(blocks=filter_block_names(sorted(objs)), high_level_state=hls,
                                             pddl_goal=s["pddl_goal"],
                                             valid_block_subtypes=parse_block_subtypes(str(DOMAIN)))


def ff(problem_text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p.pddl"
        p.write_text(problem_text.replace("(handempty", "(gripper_at_init)\n        (handempty", 1)
                     if "(gripper_at_init)" not in problem_text else problem_text)
        r = subprocess.run([str(default_ff_binary()), "-o", str(DOMAIN), "-f", str(p)], capture_output=True,
                           text=True, timeout=120, cwd=d)
    raw = r.stdout + r.stderr
    if "found legal plan as follows" not in raw:
        return None
    sec = raw.split("found legal plan as follows")[1].split("time")[0].replace("step", "")
    return [ln.split(":", 1)[1].strip().lower() for ln in sec.strip().splitlines() if ":" in ln]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--episode-indices", required=True)
    ap.add_argument("--perturb", default="none")
    ap.add_argument("--permission", default="movable")
    ap.add_argument("--perturb-seed", type=int, default=0)
    a = ap.parse_args()
    idx = sq.parse_episode_indices_spec(a.episode_indices, allow_duplicates=False)
    n_feas = n = 0
    for s in sq.load_setups(a.dataset_path, episode_indices=idx):
        p = sq.perturb(s, a.perturb, random.Random(a.perturb_seed * 100003 + int(s["episode_index"])), a.permission)
        if p is None:
            continue
        n += 1
        plan = ff(oracle_problem(p))
        n_feas += plan is not None
        acts = [x for x in (plan or []) if not x.startswith(("gripper", "move_to_init"))]
        print(f"{p['episode_id']}: {'INFEASIBLE' if plan is None else f'{len(acts)} steps: ' + ' | '.join(acts[:4])}")
    print(f"== {a.perturb}/{a.permission}: feasible {n_feas}/{n}")


if __name__ == "__main__":
    main()
