# STATUS (updated 2026-12-31)

**Running:** user unit `tb-ftfill` (tb/queue_ftfill.sh, started Dec 31 11:36, roughly a day in total). Phases A (FT-Adj 16k
repeats + steering), B (clips), C (steering on the other fine-tunes), D (FT-Adj+Clean training + evaluation).
Log: ext/toyblocks/runs/queue_ftfill.log; phase markers queue_ftfill.{A,B,C,D}. Resumes by itself after a reboot (tb-resume.service).
`tb-interp` (tb/queue_interp.sh, weight blends) is waiting for phase D; relaunch it by hand after a reboot.
`tb-vid2` (tb/queue_vid2.sh, moved-target clips) is waiting for tb-interp; same caveat.
Do NOT edit queue_ftfill.sh while it runs, or start a second eval pipeline (fixed ports 8000/8001).
**Done:** clean gate, noise floor, perturbed families, permission switch, gap / tower / reach sweeps, grasp-mode
repeats, FT data audit, FT-Mix, FT-Clean, FT-Adjacent (2k/4k/8k/16k), steering on fine-tuned checkpoints.
**Phase A done Dec 31 15:49:** FT-Adj 16k is fully evaluated. No significant own-family gain (+10), 29 points lost on moved targets, never
significantly better than frozen + steering (results/ft_adj_direct.md). B (clips) done 16:23; C (steering on every fine-tune) done 23:22: steering helps on neighbour / tower after fine-tuning too, but no fine-tune + steering beats frozen + steering. D (FT-Adj+Clean) is training.
**Latest result (Dec 20 queue, analysed Dec 31):** results/ft_adj_v1.md, results/all_results.md. The specialist has
no significant gain on its own family and loses 28 points on moved-target scenes at 16k; steering still helps on
top of fine-tuned models.
**Next:** weight interpolation frozen <-> specialist, then steer-then-distil, then unseen combined perturbation (IDEAS.md section 4).
**Report:** report/steer_vs_ft_log.html, rebuilt Dec 31 23:30; page https://claude.ai/artifact/4rKAuodhDEyAHV753KE3Co (new; the Dec 18 page is not reachable from this login).
