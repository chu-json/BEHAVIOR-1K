# STATUS (updated 2026-12-31)

**Running:** nothing. The GPU is unusable until a reboot: an unattended driver update (580.196.07 -> 580.196.11) no
longer matches the loaded kernel module. No queue restarts at boot (tb-ftadj is done, its resume marker is gone).
**Done:** clean gate, noise floor, perturbed families, permission switch, gap / tower / reach sweeps, grasp-mode
repeats, FT data audit, FT-Mix, FT-Clean, FT-Adjacent (2k/4k/8k/16k), steering on fine-tuned checkpoints.
**Latest result (Dec 20 queue, analysed Dec 31):** results/ft_adj_v1.md, results/all_results.md. The specialist has
no significant gain on its own family and loses 28 points on moved-target scenes at 16k; steering still helps on
top of fine-tuned models.
**Next:** repeat FT-Adjacent 16k (off + steering); neighbour + clean replay; longer specialist training; then LoRA /
wider action band / unseen combined perturbation. FT-Adjacent clips for the report are not recorded yet.
**Report:** local source report/steer_vs_ft_log.html is up to date; the published artifact is still v11 (Dec 18).
