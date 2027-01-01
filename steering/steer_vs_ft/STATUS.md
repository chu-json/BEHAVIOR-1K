# STATUS (updated 2027-01-01 07:00)

**Running, one after the other** (never start a second eval pipeline: fixed ports 8000/8001; do not edit a queue script while it runs):
1. `tb-interp` (tb/queue_interp.sh): blends of frozen and specialist weights, then FT-Adj 8k with averaged weights. Started Jan 1 06:44, ~10 h.
2. `tb-vid2` (tb/queue_vid2.sh): moved-target clips where frozen succeeds and the specialist fails.
3. `tb-replay2` (tb/queue_replay2.sh): remaining steering runs on FT-Adj+Clean.
Logs: ext/toyblocks/runs/queue_{interp,vid2,replay2}.log, markers queue_*.DONE. None restart after a reboot; relaunch each with
`systemd-run --user --unit=tb-NAME --collect /bin/bash <path>`, in this order (finished runs are skipped).
**Done:** queue_ftfill (all phases A-D): every fine-tuned model has 2 unsteered runs at its final checkpoint on every family.
**Latest result:** FT-Adj+Clean is the first fine-tune with a clear gain on its own family (+21, level with steering's +18), without losing clean
scenes, but it still loses 15 points on moved targets. The specialist loses 29 there and gains +10 (n.s.) at home. Steering helps on
neighbour / tower before and after fine-tuning; no fine-tune + steering measurably beats frozen + steering. See results/ft_adj_direct.md.
**Next:** analyse blends and averaged weights, then steer-then-distil, equal-demo-count replay control, unseen combined perturbation (IDEAS.md section 4).
**Report:** report/steer_vs_ft_log.html; page https://claude.ai/artifact/4rKAuodhDEyAHV753KE3Co
