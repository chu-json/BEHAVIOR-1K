# STATUS (updated 2026-12-12 11:50)

**Running:** tb-day3: rerun of all perturbed conditions with the fixed generator v2 (adjacent 40 eps, tower 29,
ontop 30; frozen x2, guide, guide+trajopt, protected; videos on 4 runs). ~3-4 h.
**Done:** clean gate 24/30; noise floor (stack == official); clean steering n.s.; checker predicts clean knocks
(AUC 0.8-0.97). Perturbed results from v1 generator INVALID (spawn artifacts) -> archived, rerunning.
**Next:** analyze day 3; watch videos of pick-phase knocks; decide whether geometric steering can help at all
(if adjacent knocks are physical contact during the grasp, the fix is a different intervention: gripper yaw /
grasp choice, or fine-tuning); start the fine-tune arm (FT_RECIPE.md).
**Blockers / decisions for the user:**
- GPU priority: I deferred the old Franka queue (franka-rest: boxtf / Stage B / cfg sweep) in favour of this study.
- Pushing: AGENTS.local.md says push to the fork often; the new brief says "do not push externally without
  permission". I am committing locally on `research/steer-vs-ft` and NOT pushing until you confirm.
