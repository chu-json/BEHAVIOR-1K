# Progress reports (claude.ai artifacts)

All reports for this project, newest first. They are private claude.ai pages: open them while logged in as the owner.

| Report | Covers | Link |
|---|---|---|
| **Steer vs Fine-Tune Log (current)** | Dec 11 – Jan 1: as below, plus the 16k specialist repeated, steering on every fine-tune, neighbour + clean fine-tune, weight blends (v14 Jan 1) | https://claude.ai/artifact/4rKAuodhDEyAHV753KE3Co |
| Steer vs Fine-Tune Log (old page, up to Dec 18) | Dec 11– : ToyBlocks + ManiFlow-TB, when is steering enough (gate, noise floor, perturbations, permission, sweep, grasp mode, rollout gallery v8, support edge v9 Dec 15, FT chapter + clips in chapters v10 Dec 17) | https://claude.ai/artifact/FEXUzhTgjWevxYH4SSUmCa |
| Steerable Policy Log | Dec 2–11: box steering on the Franka; forgetting test (Comet pt50 vs radio SFT) | https://claude.ai/artifact/B8MusSTsRhkQ6xn7U6vKSr |
| Radio Fine-Tune Log | Nov 21 – Dec 4: pi0.5 radio fine-tunes, CyberWAM comparison (**the style template**) | https://claude.ai/artifact/KUvJtdsoGJw3W8r4rB6EXC |
| CyberWAM Radio Log | CyberWAM on the radio task | https://claude.ai/artifact/4aAfPJnPxRdH5Ma26kGKLQ |
| Radio Steering Log | up to Nov 21: first steering experiments on the radio | https://claude.ai/artifact/TCmuKtkKRpUiiba4epM2T1 |
| Search Path Hints | Nov 17: search-path hints for finding the radio | https://claude.ai/artifact/E5bLD8VtFMkYLHYNyjPEa3 |
| Radio Prompt Rollouts | Nov 12: prompt variations on the radio | https://claude.ai/artifact/QovHugAvtWgyjHQ1bwp3d6 |

## Report style (follow for every new report)

Template: **Radio Fine-Tune Log**. Same visual family (tokens, layout, light/dark) for every report.

- **When:** make a new report at each new set of experiments, a new idea or direction, or a finished sequence of
  runs. Keep it a **new artifact per period** covering everything since the last one; while a period is still open,
  update that period's artifact in place (same URL). Add every new link to the table above and push.
- **Structure:** header with date range, a one-paragraph summary and a timeline; a **headline** chart up front (success
  or steer accuracy, with the chance / ceiling reference bars); then **chapters in chronological order**, each with:
  what we tried and why → a picture or chart → example rollout clips (4× speed, ~0.3 MB each, successes *and*
  failures) → a one-line takeaway.
- **Evidence:** dot grids, one dot per trial in the same (instance, seed) order across conditions; paired
  before/after tables; ≥ 20 paired trials per condition, with a paired test (sign / McNemar) and a 95% interval.
- **Ending:** a status list (done / partly / didn't work / running / queued / lesson) and "what comes next".
- **Language:** plain and simple; define every metric in one line where it is first used.
