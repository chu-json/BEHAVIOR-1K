# STATUS (updated 2027-01-02 04:59)

**Running** (never start a second eval pipeline: fixed ports 8000/8001; do not edit a queue script while it runs):
1. `tb-confirm` (tb/queue_confirm.sh): Test part DONE (results/confirm_test.md); now second blend runs on Val.
2. `tb-test2` (tb/queue_test2.sh), waits for 1: second Test runs of steering, FT-Adj+Clean, specialist, blend + steering (post hoc).
   t_* runs are Test scenes: never pair them with Val runs. Test 500-999 must stay untouched.
Logs: ext/toyblocks/runs/queue_{confirm,test2}.log, markers queue_*.DONE. It does not restart after a reboot; relaunch with
`systemd-run --user --unit=tb-NAME --collect /bin/bash <path>` (finished runs are skipped).
**Done:** queue_ftfill (all phases A-D): every fine-tuned model has 2 unsteered runs at its final checkpoint on every family.
**Latest result:** FT-Adj+Clean is the first fine-tune with a clear gain on its own family (+21, level with steering's +18), without losing clean
scenes, but it still loses 15 points on moved targets. The specialist loses 29 there and gains +10 (n.s.) at home. Steering helps on
neighbour / tower before and after fine-tuning; no fine-tune + steering measurably beats frozen + steering. See results/ft_adj_direct.md.
**Also done:** steering on FT-Adj+Clean (queue_replay2): neighbour 0.75, tower 0.73; not measurably above frozen + steering.
**Limit:** dev scenes cover few distinct goals (neighbour 4, tower 5); see RESEARCH_LOG.md.
**FRESH TEST SCENES (Jan 2), read this first:** the 25% blend is not confirmed (+1 on neighbour + tower). Steering's success gain is +8 n.s. (dev +21),
though it still cuts knocks by 21 points; they become timeouts. The specialist's moved-target loss holds (-27). Dev gains above are inflated.
**Next:** second Test runs; then study stalls under steering on DEV scenes (never on Test), then IDEAS.md section 4.
**Report:** report/steer_vs_ft_log.html; page https://claude.ai/artifact/4rKAuodhDEyAHV753KE3Co
