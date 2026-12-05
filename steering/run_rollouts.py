"""Run N rollouts of a websocket policy (e.g. Comet via steering/comet_server.py) and log one CSV row each.

Uses this fork's BatchedEvaluator (num_envs=1) in-process, so Isaac Sim launches once for all rollouts.
Start the policy server first, then (behavior env, from the repo root):

    OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES python steering/run_rollouts.py \
        --instances 242 --seeds 0 --max-steps 4299 --resolution full --output-dir steering/runs/one

Instances are BEHAVIOR task-instance ids loaded with mode="train" (the 2025 validation ids for
turning_on_radio live in the train range; their files are identical in the 2025 and 2026 instance sets).
Rollout i uses instance instances[i % len(instances)] and seed seeds[i] (or base_seed + i).

CyberWAM (2026 WAM; server: steering/wam_server.py): add --policy-profile cyberwam (RGB-D, robot-frame base_qvel,
32-step chunk replay). The assist/recovery options pause the policy mid-chunk; with chunk replay the client resumes
the leftover chunk, so treat those combinations as untested.
"""

import argparse
import csv
import logging
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)  # so hydra can import steering.compat_wrapper

# 2025 challenge validation instances for turning_on_radio: first 10 of the 20 in
# 2025-challenge-task-instances/metadata/test_instances.csv (Comet's reported "validation" protocol).
RADIO_2025_VAL = [242, 295, 211, 203, 109, 181, 197, 187, 214, 139]
WRAPPERS = {
    "full": "steering.compat_wrapper.CompatFullResWrapper",
    "224": "steering.compat_wrapper.CompatWrapper",
    "full_vision": "steering.compat_wrapper.SteerVisionWrapper",  # + seg/depth (auto with --overlay/--depth-target)
    "full_rgbd": "steering.compat_wrapper.CyberWAMWrapper",  # RGB + depth, robot-frame base_qvel (--policy-profile cyberwam)
}
CSV_FIELDS = [
    "rollout",
    "task",
    "instance_id",
    "seed",
    "success",
    "q_score",
    "success_step",
    "steps",
    "max_steps",
    "wall_time_s",
    "steps_per_sec",
    "policy_time_s",
    "resolution",
    "world_frame_base_qvel",
    "base_mass_kg",
    "full_scene",
    "stale_grasp_at_start",
    "video_path",
    "json_path",
]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="turning_on_radio")
    ap.add_argument("--instances", type=int, nargs="+", default=RADIO_2025_VAL)
    ap.add_argument("-n", "--num-rollouts", type=int, default=None, help="Default: one per instance.")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="One per rollout. Default: base_seed + i.")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=4299, help="Episode timeout. 4299 = 2025 protocol for radio.")
    ap.add_argument("--resolution", choices=sorted(WRAPPERS), default="full", help="Camera render resolution.")
    ap.add_argument(
        "--policy-profile",
        choices=("comet", "cyberwam"),
        default="comet",
        help="comet (default): 2025-trained policies, one request per step, the --resolution wrapper. "
        "cyberwam: 2026 CyberWAM WAM server (steering/wam_server.py): RGB-D full-res obs, fork-native robot-frame "
        "base_qvel, 32-step action-chunk replay (= official eval --replay-action-chunk-size 32).",
    )
    ap.add_argument(
        "--robot-frame-base-qvel",
        action="store_true",
        help="Disable compat fix #3 (keep the fork's robot-frame base_qvel).",
    )
    ap.add_argument(
        "--keep-stale-grasps",
        action="store_true",
        help=(
            "Reproduce the fork evaluator bug: an assisted grasp left over from the previous rollout survives into "
            "the next instance (robot.reset() does not release it) and drags the radio off the table. By default "
            "we release all grasps before loading each instance."
        ),
    )
    ap.add_argument(
        "--base-mass",
        choices=("eval", "default"),
        default="eval",
        help="eval = fork evaluator's 250 kg base override; default = robot asset's own base mass (2025 eval had no override).",
    )
    ap.add_argument(
        "--full-scene",
        action="store_true",
        help="Load the whole house (2025 eval default) instead of only the task's rooms (fork default).",
    )
    ap.add_argument(
        "--align-assist",
        action="store_true",
        help="Causal test (steering/align_assist.py): when the base stops near the radio >threshold off-heading, "
        "pause the policy, rotate in place to face the radio, then resume.",
    )
    ap.add_argument("--assist-threshold-deg", type=float, default=15.0)
    ap.add_argument(
        "--approach-assist",
        type=float,
        default=None,
        metavar="STANDOFF_M",
        help="Shared-autonomy start (steering/align_assist.py ApproachAssist): drive to this distance from the radio, "
        "facing it, before handing over to the policy.",
    )
    ap.add_argument(
        "--inject-target",
        action="store_true",
        help="Send the radio button position (robot frame) to the "
        "policy server each step, for its best-of-N critic (privileged information).",
    )
    ap.add_argument(
        "--overlay", choices=["tint", "dim", "outline"], default=None, help="Radio-box overlay on the RGB inputs."
    )
    ap.add_argument("--overlay-cams", choices=["all", "head"], default="all", help="Which cameras get the overlay.")
    ap.add_argument(
        "--depth-target", action="store_true", help="Send a depth+segmentation radio estimate as steering_target."
    )
    ap.add_argument("--recovery", action="store_true", help="Failure monitor + back off / re-approach / retry.")
    ap.add_argument("--inject-obstacles", action="store_true", help="Send clutter positions (base frame) for best-of-N.")
    ap.add_argument("--record-demos", default=None, help="Save each rollout as a demo (steering/demo_recorder.py).")
    ap.add_argument("--record-only-success", action="store_true")
    ap.add_argument(
        "--press-assist", action="store_true", help="Last-mile scripted IK press when the hand stalls near the button."
    )
    ap.add_argument("--clutter", type=int, default=0, help="Distractor objects around the radio (steering/perturb.py).")
    ap.add_argument("--clutter-invisible", action="store_true",
                    help="Clutter stays physical but is hidden from the cameras (visual vs physical diagnostic).")
    ap.add_argument("--occluder", action="store_true", help="Panel partially hiding the radio from the start view.")
    ap.add_argument("--radio-yaw-deg", type=float, default=0.0, help="Rotate the radio at episode start.")
    ap.add_argument("--perturb-seed", type=int, default=0, help="Layout seed (combined with the rollout seed).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument(
        "--trace", action="store_true", help="Write a per-step diagnostic trace (steering/rollout_trace.py)."
    )
    args = ap.parse_args()
    if args.overlay or args.depth_target:
        args.resolution = "full_vision"
    args.action_chunk_size = 0
    if args.policy_profile == "cyberwam":
        if args.overlay or args.depth_target:
            ap.error("--overlay/--depth-target are not supported with --policy-profile cyberwam yet")
        args.resolution = "full_rgbd"
        args.robot_frame_base_qvel = True  # 2026 demos (CyberWAM's training data) are robot frame
        args.action_chunk_size = 32  # the server returns 32x23 and requires K=32 (or 0)
    return args


def main():
    args = parse_args()
    n = args.num_rollouts or len(args.instances)
    seeds = args.seeds or [args.base_seed + i for i in range(n)]
    assert len(seeds) == n, f"got {len(seeds)} seeds for {n} rollouts"
    write_video = not args.no_video

    from omegaconf import OmegaConf

    import omnigibson as og
    import omnigibson.eval.evaluator as evaluator_mod
    from omnigibson.eval.evaluator import BatchedEvaluator
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.macros import gm

    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False  # same as eval.py headless default

    out_dir = os.path.abspath(args.output_dir)
    json_dir, video_dir = os.path.join(out_dir, "json"), os.path.join(out_dir, "videos")
    os.makedirs(json_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "rollouts.csv")
    new_csv = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0  # a killed run can leave it empty

    seed_everything(seeds[0])
    cfg = OmegaConf.create(
        {
            "env_wrapper": {"_target_": WRAPPERS[args.resolution]},
            "policy_name": "websocket",
            "model": {
                "_target_": "omnigibson.eval.policies.WebsocketPolicy",
                "host": args.host,
                "port": args.port,
                "action_chunk_size": args.action_chunk_size,
            },
            "headless": True,
            "partial_scene_load": not args.full_scene,
            "max_steps": args.max_steps,
            "write_video": write_video,
            "mode": "train",
            "seed": seeds[0],
            "num_envs": 1,
            "task": {"name": args.task},
            "robot": None,
        }
    )

    if args.base_mass == "default":
        # Undo the evaluator's base-mass override right after it is applied (mass writes need the sim stopped).
        orig_apply = evaluator_mod.BatchedEvaluator._apply_robot_eval_settings

        def apply_keep_default_mass(self):
            r = self.instance_eval_states[0].env_accessor.robot
            default_mass = r.base_footprint_link.mass
            orig_apply(self)
            og.sim.stop()
            r.base_footprint_link.mass = default_mass
            og.sim.play()

        evaluator_mod.BatchedEvaluator._apply_robot_eval_settings = apply_keep_default_mass

    perturber = None
    if args.clutter or args.occluder or args.radio_yaw_deg:
        from steering.perturb import ScenePerturber, extra_object_configs

        perturber = ScenePerturber(args.clutter, args.occluder, args.radio_yaw_deg, args.perturb_seed,
                                   clutter_invisible=args.clutter_invisible)
        extra = extra_object_configs(args.clutter, args.occluder)
        orig_env_init = og.Environment.__init__

        def env_init_with_extras(self, configs, *a, **kw):
            configs = dict(configs)
            configs["objects"] = list(configs.get("objects") or []) + extra
            return orig_env_init(self, configs, *a, **kw)

        og.Environment.__init__ = env_init_with_extras

    with BatchedEvaluator(cfg) as evaluator, open(csv_path, "a", newline="") as f:
        fields = CSV_FIELDS
        if args.trace:
            from steering.rollout_trace import SUMMARY_FIELDS

            fields = CSV_FIELDS + ["trace_path"] + SUMMARY_FIELDS
        if args.align_assist:
            fields = fields + ["assist_interventions", "assist_log"]
        elif args.approach_assist is not None:
            fields = fields + ["approach_log"]
        elif args.recovery:
            fields = fields + ["recoveries", "recovery_log"]
        elif args.press_assist:
            fields = fields + ["presses", "press_log"]
        if args.record_demos:
            fields = fields + ["demo_id"]
        vision = args.resolution == "full_vision"
        if vision:
            fields = fields + ["overlay", "depth_est_n", "depth_est_err_med_m", "depth_est_err_last_m"]
            fields = fields + ["head_box_frac_med"]
            evaluator.env.overlay = args.overlay
            evaluator.env.overlay_cams = args.overlay_cams
            evaluator.env.depth_target = args.depth_target
        if perturber is not None:
            fields = fields + ["perturb", "clutter_moved_n", "clutter_tipped_n", "clutter_moved_max_cm", "occluder_moved_cm"]
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_csv:
            writer.writeheader()
        evaluator.env.world_frame_base_qvel = not args.robot_frame_base_qvel
        evaluator.env.inject_target = args.inject_target
        evaluator.env.perturber = perturber
        evaluator.env.inject_obstacles = args.inject_obstacles

        # Time spent waiting on the policy server (vs. simulating), per rollout.
        policy_time = [0.0]
        forward = evaluator.policy.forward

        def timed_forward(*a, **kw):
            t = time.perf_counter()
            out = forward(*a, **kw)
            policy_time[0] += time.perf_counter() - t
            return out

        evaluator.policy.forward = timed_forward

        assist = None
        if args.align_assist:
            from steering.align_assist import AlignAssist

            assist = AlignAssist(evaluator, threshold_deg=args.assist_threshold_deg)
            evaluator.policy.forward = assist.wrap(evaluator.policy.forward)
        elif args.approach_assist is not None:
            from steering.align_assist import ApproachAssist

            assist = ApproachAssist(evaluator, standoff_m=args.approach_assist)
            evaluator.policy.forward = assist.wrap(evaluator.policy.forward)
        elif args.recovery:
            from steering.align_assist import RecoveryAssist

            assist = RecoveryAssist(evaluator)
            evaluator.policy.forward = assist.wrap(evaluator.policy.forward)
        elif args.press_assist:
            from steering.press_assist import PressAssist

            assist = PressAssist(evaluator)
            evaluator.policy.forward = assist.wrap(evaluator.policy.forward)

        recorder = None
        if args.record_demos:
            from steering.demo_recorder import DemoRecorder

            recorder = DemoRecorder(args.record_demos, only_success=args.record_only_success)
            evaluator.policy.forward = recorder.wrap(evaluator.policy.forward)

        tracer = None
        if args.trace:
            from steering.rollout_trace import RolloutTracer

            tracer = RolloutTracer(evaluator, os.path.join(out_dir, "traces"))
            tracer.assist = assist
            apply_actions = evaluator._apply_actions
            step_count = [0]

            def traced_apply_actions(*a, **kw):
                out = apply_actions(*a, **kw)
                step_count[0] += 1
                tracer.record(step_count[0])
                return out

            evaluator._apply_actions = traced_apply_actions

        for i in range(n):
            instance, seed = args.instances[i % len(args.instances)], seeds[i]
            seed_everything(seed)
            evaluator.env.rollout_seed = seed
            robot = evaluator.instance_eval_states[0].env_accessor.robot
            stale = {arm: obj.name for arm, obj in robot._ag_obj_in_hand.items() if obj is not None}
            if stale and not args.keep_stale_grasps:
                for arm in stale:
                    robot.release_grasp_immediately(arm=arm)
            print(f"=== stale assisted grasp before rollout {i + 1}: {stale or 'none'}", flush=True)
            policy_time[0] = 0.0
            if assist is not None:
                assist.reset()
            if recorder is not None:
                recorder.reset()
            if vision:
                evaluator.env.reset_stats()
            if tracer is not None:
                tracer.reset()
                step_count[0] = 0
            print(f"=== rollout {i + 1}/{n}: instance {instance}, seed {seed}", flush=True)
            t0 = time.perf_counter()
            # rollout_id=seed so file names are <task>_<instance>_<seed>.{json,mp4}
            res = evaluator.run(
                [instance],
                write_video=write_video,
                video_path=video_dir,
                metrics_dir=json_dir,
                rollout_id=seed,
                video_fps=args.video_fps,
            )[instance]
            wall = time.perf_counter() - t0
            success = bool(res["success"])
            stem = f"{args.task}_{instance}_{seed}"
            row = {
                "rollout": i,
                "task": args.task,
                "instance_id": instance,
                "seed": seed,
                "success": int(success),
                "q_score": res.get("q_score", {}).get("final"),
                # Episodes terminate on success, so the success step is the episode length.
                "success_step": res["steps"] if success else "",
                "steps": res["steps"],
                "max_steps": args.max_steps,
                "wall_time_s": round(wall, 1),
                "steps_per_sec": round(res["steps"] / wall, 2),
                "policy_time_s": round(policy_time[0], 1),
                "resolution": args.resolution,
                "world_frame_base_qvel": int(not args.robot_frame_base_qvel),
                "base_mass_kg": round(float(robot.base_footprint_link.mass), 1),
                "full_scene": int(args.full_scene),
                "stale_grasp_at_start": ";".join(f"{a}:{o}" for a, o in stale.items())
                + (" (kept)" if stale and args.keep_stale_grasps else " (released)" if stale else ""),
                "video_path": os.path.join(video_dir, stem + ".mp4") if write_video else "",
                "json_path": os.path.join(json_dir, stem + ".json"),
            }
            if assist is not None:
                row.update(assist.summary())
            if perturber is not None:
                row["perturb"] = ";".join(f"{k}={v}" for k, v in evaluator.env.perturb_log.items())
                try:  # never let the metric kill a run
                    row.update(perturber.disturbance())
                except Exception as e:  # noqa: BLE001
                    print(f"=== disturbance metric failed: {e!r}", flush=True)
            if vision:
                row.update(overlay=f"{args.overlay or ''}:{args.overlay_cams}", **evaluator.env.summary())
            if recorder is not None:
                row["demo_id"] = recorder.finish(instance, seed, success)
            if tracer is not None:
                row["trace_path"], summary = tracer.finish(stem)
                row.update(summary)
            writer.writerow(row)
            f.flush()
            print(f"=== rollout {i + 1}/{n} done: {row}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
