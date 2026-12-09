"""Steerability evaluation for E1 (steering/PLAN_steerable_policy.md section 4) with a LeRobot policy.

For each evaluation scene (seeded, never used for training) the same scene is rebuilt once per candidate object with
the annotation on that candidate; the policy runs; we record which object (if any) ends up lifted.
  steer accuracy   = P(lifted object == annotated object)              (chance 1/K)
  wrong-object     = P(a different object lifted)
  no-pick          = P(nothing lifted)
  scene follow     = P(all K candidates in a scene followed)          (strict counterfactual flip test)

    cd my_franka && OMNIGIBSON_HEADLESS=1 python ../steering/franka_steer/eval_choice.py \
        --ckpt <run>/checkpoints/last/pretrained_model --annot box --scenes 20 --out results.json [--heldout]
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "my_franka")]

import numpy as np  # noqa: E402
import torch as th  # noqa: E402

import omnigibson as og  # noqa: E402

import pick_common as pc  # noqa: E402
from annot import annotate, resize  # noqa: E402
from collect_choice import HELDOUT, TASKS, aabb_box, build_cfg_224, sample_scene, scale_box, setup_scene  # noqa: E402
from to_lerobot_choice import SIZE  # noqa: E402

EVAL_BASE_SEED = 900_000


def load_policy(ckpt, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": {"device": device}})  # fmt: skip
    return policy, pre, post


def to_t(img):
    return th.from_numpy(img).permute(2, 0, 1).float().div(255)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--annot", default="box", choices=["box", "point", "tint", "none"])
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--heldout", action="store_true", help="scenes include held-out categories (generalisation split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scene", default="stagea", choices=["stagea", "stageb"],
                    help="stageb: dense apple-specialist scenes from collect_stageb.py")
    ap.add_argument("--targets", default="all", choices=["all", "specialist"],
                    help="specialist: only annotate/evaluate the apple (Stage B task success)")
    ap.add_argument("--cfg-w", type=float, default=None,
                    help="annotation guidance weight (cfg_sampler.py): eps_none + w (eps_annot - eps_none)")
    args = ap.parse_args()
    policy, pre, post = load_policy(args.ckpt, args.device)
    runner = None
    if args.cfg_w is not None:
        from cfg_sampler import GuidedRunner

        runner = GuidedRunner(policy, args.cfg_w)
    env = og.Environment(configs=build_cfg_224())
    robot = env.scene.robots[0]
    wrist = list(robot.sensors.values())[0]
    ext = env.external_sensors[0]["ext_cam"]
    objs = {n: env.scene.object_registry("name", f"obj_{n}") for n, *_ in TASKS}
    pool = [n for n, *_ in TASKS if args.heldout or n not in HELDOUT]
    sampler, base_seed = sample_scene, EVAL_BASE_SEED
    if args.scene == "stageb":
        import collect_choice
        import collect_stageb

        collect_choice.MIN_SEP = collect_stageb.MIN_SEP
        sampler, base_seed = collect_stageb.sample_scene_specialist, EVAL_BASE_SEED + 50_000
    results = []
    for sc in range(args.scenes):
        rng = np.random.default_rng(base_seed + sc)
        lay, names, spots, _ = sampler(rng, pool)
        if args.heldout and not any(n in HELDOUT for n in names):
            names[0] = HELDOUT[sc % len(HELDOUT)]  # make sure each held-out scene contains a held-out category
        yaw_seed = int(rng.integers(1 << 30))
        cands = range(len(names)) if args.targets == "all" else [names.index("apple")]
        for k in cands:
            setup_scene(env, objs, ext, lay, names, spots, k, yaw_seed)
            rest = {n: objs[n].get_position_orientation()[0][2].item() for n in names}
            policy.reset()
            if runner:
                runner.reset()
            prev = pc.OPEN
            for t in range(pc.MAX_EPISODE_STEPS):
                s = pc.get_state(env, prev)
                e = ext.get_obs()[0]["rgb"][..., :3].cpu().numpy().astype(np.uint8)
                # identical to training: shrink to the stored resolution first, then draw on the scaled box
                e_plain = resize(e, SIZE)
                e = annotate(e_plain, scale_box(aabb_box(ext, objs[names[k]])), args.annot)
                w = resize(wrist.get_obs()[0]["rgb"][..., :3].cpu().numpy().astype(np.uint8), SIZE)
                state = th.tensor(np.concatenate([s["eef"].numpy(), s["fingers"].numpy(), [s["prev_grip"], s["grasping"]]]),
                                  dtype=th.float32)[None]  # fmt: skip
                task = "pick up the marked object" if args.annot != "none" else "pick up an object"
                obs = {"observation.images.ext": to_t(e), "observation.images.wrist": to_t(w), "observation.state": state,
                       "task": [task]}  # fmt: skip
                with th.inference_mode():
                    if runner:
                        plain = dict(obs, **{"observation.images.ext": to_t(e_plain), "observation.state": state.clone()})
                        a = post(runner.select_action(pre(obs), pre(plain)))[0].cpu()
                    else:
                        a = post(policy.select_action(pre(obs)))[0].cpu()
                grip = pc.OPEN if a[3] >= 0 else pc.CLOSE
                env.step(pc.to_env_action(env, s, th.cat([a[:3].clamp(-pc.MAX_STEP, pc.MAX_STEP), th.tensor([grip])])))
                prev = grip
                lifted_now = [n for n in names if objs[n].get_position_orientation()[0][2].item() - rest[n] > pc.SUCCESS_LIFT]
                if lifted_now and s["eef"][2] > 0.17:
                    break
            lifted = [n for n in names if objs[n].get_position_orientation()[0][2].item() - rest[n] > pc.SUCCESS_LIFT]
            r = dict(scene=sc, names=names, target=names[k], lifted=lifted, steps=t + 1,
                     correct=lifted == [names[k]], wrong=bool(lifted) and names[k] not in lifted, none=not lifted)  # fmt: skip
            results.append(r)
            print(f"scene {sc} target {names[k]:>11s} of {len(names)} -> lifted {lifted}", flush=True)
    n = len(results)
    by_scene = {}
    for r in results:
        by_scene.setdefault(r["scene"], []).append(r["correct"])
    summary = dict(ckpt=args.ckpt, annot=args.annot, heldout=args.heldout, cfg_w=args.cfg_w,
                   scene=args.scene, targets=args.targets, trials=n,
                   steer_acc=sum(r["correct"] for r in results) / n, wrong=sum(r["wrong"] for r in results) / n,
                   none=sum(r["none"] for r in results) / n,
                   scene_follow=sum(all(v) for v in by_scene.values()) / len(by_scene),
                   chance=float(np.mean([1 / len(r["names"]) for r in results])))  # fmt: skip
    json.dump(dict(summary=summary, trials=results), open(args.out, "w"), indent=1)
    print(json.dumps(summary), flush=True)
    og.shutdown()


if __name__ == "__main__":
    main()
