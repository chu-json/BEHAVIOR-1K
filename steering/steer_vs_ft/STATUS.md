# STATUS (updated 2026-12-11 23:10)

**Running:** BEHAVIOR forgetting test (ends ~04:00). Unit tb-day1 waits for it, then runs the ToyBlocks gate + frozen pilots.
Unit tb-day2 waits for tb-day1, aborts unless gateA_official >= 20/30, then runs steering arms (guide, guide+trajopt) on
clean / adjacent / tower, an adjacent top-up, and the protected-ontop permission rung (~9 runs).
**Done today:** platform chosen (ToyBlocks + ManiFlow-TB), installed, FK validated, literature + platform surveys.
**Next:** inspect gate results + videos; then guided / trajopt conditions on the perturbation families; specialist data via TAMPER-style capture + vecgen.
**Blockers / decisions for the user:**
- GPU priority: I deferred the old Franka queue (franka-rest: boxtf / Stage B / cfg sweep) in favour of this study.
- Pushing: AGENTS.local.md says push to the fork often; the new brief says "do not push externally without
  permission". I am committing locally on `research/steer-vs-ft` and NOT pushing until you confirm.
