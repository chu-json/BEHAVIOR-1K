# RESEARCH_LOG (chronological)

## 2026-12-11 (evening) — kickoff
- New direction from the user: "When should we fine-tune a robot policy, and when is inference-time steering
  sufficient?" Lab proposal saved as RESEARCH_PROPOSAL.md. Earlier work (steering/NOTES.md) reused as lessons:
  - Input-side visual prompts break fine-tuned VLAs (Comet tint 3/20); fine-tuned VLAs are prompt-blind; best-of-N
    is useless when samples have no spread (Comet 0.8 cm) -> measure sample spread before relying on selection.
  - Physical clutter failures are physical, not visual (invisible clutter did not help, Phase 0b) -> geometric
    constraint costs are the right channel.
  - Help that changes WHERE the robot goes (approach assist, retry) was the only thing that helped Comet/RLC.
  - Specialisation erased other tasks (Comet radio SFT: trash Q 0.33 -> 0.00, shoes 0.59 -> 0.00, p < 0.005).
- Platform: ToyBlocks + ManiFlow-TB chosen (see ROADMAP). Installed at /home/behavior/ext/toyblocks (repo @6fcb877,
  uv venv 20 GB, assets). ManiFlow-TB weights at ext/toyblocks/models/maniflow-tb (616 MB).
- Observed facts from the dataset/model card: scenes already have 4-10 blocks (distractor clutter is in-distribution);
  even clean held-out episodes end in a collision 30-38/128 times; two identical runs agree on 82-97/128 episodes
  (non-deterministic GPU physics) -> need paired designs and repeated runs.
- FK (tb/fk.py, torch, URDF + cuRobo spheres): matches recorded link poses to 4 um; EE = robotiq_arg2f_base_link.
- GPU busy with the BEHAVIOR forgetting test until ~04:00; deferred franka-rest (marker file
  ext/logs/franka_rest.started explains how to run it later).
- Literature agent: no paper predicts the cheapest sufficient intervention; "steering only reweights the support" is
  stated but never measured. Risk: a predictor that is just best-of-N + threshold looks trivial -> the model must be
  quantitative (compounding over decisions, separate support / checker / execution failures).
- 22:20 User feedback: best-of-N is NOT steering (outdated). Removed from the plan; steering arms = flow guidance,
  chunk trajectory optimization, heatmap/subgoal input, hierarchical re-sequencing. Frozen samples only as a
  support diagnostic. Saved to memory.
- Built the steering stack (tb/): cost.py (FK spheres + carried block vs protected boxes), steer_server.py
  (SteeredAdapter: guide / trajopt / both, logs predicted clearance per call), eval_steer.py (client hook: block
  boxes + protected mask from the eval's own collision monitor), steer_queue.py (perturbed setups: tower:H,
  adjacent:G, ontop), run_eval.sh + run_eval_pipeline_steer.sh (copied official pipeline with swappable parts),
  analyze.py (paired sign test + bootstrap).
- Checker calibration on 15.5k expert frames: predicted penetration on 0.17% of frames at 0 margin, 0% above 5 mm;
  arm links >= 9 cm from protected blocks. Geometry matches the cuRobo expert.
- Offline server smoke (fake obs, box put on the frozen EE path): frozen penetrates 4-5 cm; guide clears 3/4
  (clip-saturated every step, max |dq| 0.30 rad); trajopt clears to ~0 with max |dq| 0.14 rad; both clears 4/4.
  0.4-1.0 s per batched call. Plumbing only (fake images).
- Queue tb-day1 waits for the forgetting test (ETA ~04:00): gate official 0-29, gate via our stack (mode none),
  frozen pilots ontop / adjacent:0.005 / tower:2.
- Oracle HL reconstructs the PDDL state from the sim and replans -> a blocker stacked on the target is relocated by
  the oracle automatically (a built-in "frozen hierarchy" arm). Protected-permission variants will need the
  oracle to treat a block as immovable.
