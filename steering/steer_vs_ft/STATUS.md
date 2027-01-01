# STATUS (updated 2027-01-01 15:30)

**Running, one after the other** (never start a second eval pipeline: fixed ports 8000/8001; do not edit a queue script while it runs):
1. `tb-vid2` (tb/queue_vid2.sh): moved-target clips where frozen succeeds and the specialist fails. Started Jan 1 14:44.
2. `tb-replay2` (tb/queue_replay2.sh): remaining steering runs on FT-Adj+Clean (~2.5 h).
3. `tb-confirm` (tb/queue_confirm.sh): 25% blend on unused TEST scenes (plan + predictions in RESEARCH_LOG.md), then second blend runs on Val (~20 h).
   t_* runs are Test scenes: never pair them with Val runs. Test 500-999 must stay untouched.
Logs: ext/toyblocks/runs/queue_{vid2,replay2,confirm}.log, markers queue_*.DONE. None restart after a reboot; relaunch each with
`systemd-run --user --unit=tb-NAME --collect /bin/bash <path>`, in this order (finished runs are skipped).
**Done:** queue_ftfill (all phases A-D): every fine-tuned model has 2 unsteered runs at its final checkpoint on every family.
**Latest result:** FT-Adj+Clean is the first fine-tune with a clear gain on its own family (+21, level with steering's +18), without losing clean
scenes, but it still loses 15 points on moved targets. The specialist loses 29 there and gains +10 (n.s.) at home. Steering helps on
neighbour / tower before and after fine-tuning; no fine-tune + steering measurably beats frozen + steering. See results/ft_adj_direct.md.
**Newest lead (unconfirmed, 1 run):** keeping 25% of the specialist's weight change removes its losses and scores +24 on towers.
**Next:** analyse the confirmation, then steer-then-distil, equal-demo-count replay control, unseen combined perturbation (IDEAS.md section 4).
**Report:** report/steer_vs_ft_log.html; page https://claude.ai/artifact/4rKAuodhDEyAHV753KE3Co
