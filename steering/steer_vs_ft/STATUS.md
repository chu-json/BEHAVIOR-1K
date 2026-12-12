# STATUS (updated 2026-12-11 23:00)

**Running:** BEHAVIOR forgetting test (ends ~04:00). Unit tb-day1 waits for it, then runs the ToyBlocks gate + frozen pilots.
metadata download (tb-dl2 unit).
**Done today:** platform chosen (ToyBlocks + ManiFlow-TB), installed, FK validated, literature + platform surveys.
**Next:** official eval smoke test as soon as the GPU frees; steering server subclass + client hook (CPU work now).
**Blockers / decisions for the user:**
- GPU priority: I deferred the old Franka queue (franka-rest: boxtf / Stage B / cfg sweep) in favour of this study.
- Pushing: AGENTS.local.md says push to the fork often; the new brief says "do not push externally without
  permission". I am committing locally on `research/steer-vs-ft` and NOT pushing until you confirm.
