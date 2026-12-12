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
