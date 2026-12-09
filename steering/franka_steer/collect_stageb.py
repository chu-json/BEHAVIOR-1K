"""Stage B data for the two-stage forgetting experiment (PLAN section 8): the "specialist" task.

The mentors' example: fine-tune on an apple, with many different environments. Every episode picks the apple, in a
denser scene than Stage A (K = 5-7 objects, closer together), so the specialist gets dense within-task variation.
The box is still stored (boxes on every object), so Stage B data can be converted with the box on the apple (the
interface is kept but always points at the apple) or with no box.

The question Stage B asks: after this fine-tune, does the policy still follow a box to a *non-apple* object (Stage A
steer accuracy), and at what cost in apple success? Recipes compared: plain fine-tune, Stage A replay 10 / 30 %,
WiSE-FT weight interpolation (wise_ft.py), frozen image encoder.

Wraps collect_choice.py without changing it (the v2 Stage A collection imports it):

    cd my_franka && OMNIGIBSON_HEADLESS=1 python ../steering/franka_steer/collect_stageb.py --episodes 200 \
        --out /home/behavior/ext/data/franka_choice/stageb_apple --seed 100
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import collect_choice as cc  # noqa: E402

SPECIALIST = "apple"
K_RANGE = (5, 7)
MIN_SEP = 0.09  # Stage A: 0.11


def sample_scene_specialist(rng, names_pool, k_range=K_RANGE):
    lay, names, spots, _ = _orig_sample_scene(rng, [n for n in names_pool if n != SPECIALIST], k_range)
    i = int(rng.integers(len(names)))
    names[i] = SPECIALIST  # the apple is at a random one of the K spots
    return lay, names, spots, i


_orig_sample_scene = cc.sample_scene

if __name__ == "__main__":
    cc.MIN_SEP = MIN_SEP
    cc.sample_scene = sample_scene_specialist  # run_episode looks it up in the module at call time
    cc.main()
