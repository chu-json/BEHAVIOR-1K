# ROADMAP — When is steering enough? (steer vs fine-tune)

Branch `research/steer-vs-ft`. Background: RESEARCH_PROPOSAL.md (lab draft). Platform survey: PLATFORMS.md.
Literature: LITERATURE.md. Ideas: IDEAS.md. Lab log: RESEARCH_LOG.md. Numbers: RESULTS.md. Now: STATUS.md.

## Objective (working version)
Given a frozen competent policy and a new constraint, measure which intervention level recovers performance
(select / guide / re-sequence / train), and test whether cheap probes of the policy's **support** at saved states
predict that level before any demonstrations are collected.

## Platform decision (2026-12-11)
ToyBlocks (Isaac Lab 2.3.2 / Isaac Sim 5.1) + released ManiFlow-TB (322.5M flow-matching policy, oracle HL plans,
target heatmap, absolute joint-target chunks). Reasons: competent released policy we did not train, plain Euler
sampler (easy cost guidance), cuRobo expert + TAMPER for specialist demos, built-in "non-goal block moved =
collision" metric, PDDL success. Fallback: LIBERO + pi05_libero. Transfer: BEHAVIOR (existing infra).

## Milestones
- [x] M0 Install ToyBlocks (ext/toyblocks, own uv venv), ManiFlow-TB weights, FK validated (4 um vs recorded poses).
- [ ] M1 Gate A: reproduce official eval on a small Easy-val sample; then single-skill (stack) clear layouts with
      oracle plan; target >= 24/30. Measure VRAM, wall time, collision rate.
- [ ] M2 Steering stack: server subclass with cost-gradient guidance in the Euler loop (+ chunk trajectory
      optimization variant), client hook sending block poses + protected mask, FK sphere-vs-box clearance cost.
      No best-of-N (user: not steering). Frozen samples only as a support diagnostic.
- [ ] M3 Pilot on in-distribution collisions (released model, Easy val): frozen vs guided vs trajectory-optimized vs heatmap/subgoal.
- [ ] M4 Constraint dial scenes: blocker placed along the approach path -> adjacent -> on top of the target;
      protected vs movable; tight-grasp variants. Paired layouts.
- [ ] M5 Support probe (diagnostic): fraction of frozen samples in F at saved states, and the guidance push needed
      to enter F; does it predict which steering level works?
- [ ] M6 Hierarchical arm: relocate a movable blocker with existing skills (oracle HL edit), verify, continue.
- [ ] M7 Specialist: cuRobo demos on the shifted family (50 -> 200), fine-tune ManiFlow; replay variant; retention
      on clean Easy val + responsiveness (permission reversal).
- [ ] M8 Decision rule: calibrate on some families, predict on held-out families, compare with all arms.

## Queue (GPU, in order)
1. (running, other study) BEHAVIOR forgetting test -> ends ~04:00 Dec 12. franka-rest deferred.
2. M1 gate runs.
3. M3 pilot.
