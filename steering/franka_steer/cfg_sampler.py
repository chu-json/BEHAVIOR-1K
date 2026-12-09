"""Classifier-free guidance on the annotation for a LeRobot diffusion policy (PLAN section 8, "strength knob").

Each denoising step runs the U-Net on two conditionings that share the same noisy sample:
  eps_box  : observation with the annotation drawn
  eps_none : the same observation without it
  eps      = eps_none + w * (eps_box - eps_none)
w = 1 is the ordinary policy on the annotated image, w = 0 the policy on the plain image, w > 1 pushes harder toward
"what the annotation adds" (TAG, arXiv 2603.24584, did this with erased-target images on pi0/pi0.5). The policy should
have seen un-annotated frames in training (to_lerobot_choice.py --text-frac 0.1) so that eps_none is meaningful.

The runner reproduces LeRobot's select_action bookkeeping (n_obs_steps history, n_action_steps queue) without editing
LeRobot: it calls policy.diffusion._prepare_global_conditioning and policy.diffusion.unet directly.
"""

from collections import deque

import torch as th

OBS_STATE = "observation.state"


class GuidedRunner:
    def __init__(self, policy, w):
        self.p, self.w = policy, float(w)
        self.cfg = policy.config
        self.reset()

    def reset(self):
        n = self.cfg.n_obs_steps
        self.hist = {"box": deque(maxlen=n), "none": deque(maxlen=n)}
        self.queue = deque()

    def _push(self, key, obs):
        item = {OBS_STATE: obs[OBS_STATE], "img": th.stack([obs[k] for k in self.cfg.image_features], dim=-4)}
        h = self.hist[key]
        while len(h) < h.maxlen - 1:  # first step: fill the history with copies (LeRobot populate_queues)
            h.append(item)
        h.append(item)

    def _batch(self):
        out = {}
        for k, name in ((OBS_STATE, OBS_STATE), ("img", "observation.images")):
            out[name] = th.cat([th.stack([it[k] for it in self.hist[c]], dim=1) for c in ("box", "none")], dim=0)
        return out  # leading dim 2: [box, none]

    @th.no_grad()
    def _sample(self, noise=None):
        d = self.p.diffusion
        gc = d._prepare_global_conditioning(self._batch())  # (2, D)
        x = noise if noise is not None else th.randn(1, self.cfg.horizon, self.cfg.action_feature.shape[0],
                                                     device=gc.device, dtype=gc.dtype)  # fmt: skip
        d.noise_scheduler.set_timesteps(d.num_inference_steps)
        for t in d.noise_scheduler.timesteps:
            tt = th.full((2,), t, dtype=th.long, device=gc.device)
            eps_box, eps_none = d.unet(x.expand(2, -1, -1), tt, global_cond=gc).chunk(2)
            eps = eps_none + self.w * (eps_box - eps_none)
            x = d.noise_scheduler.step(eps, t, x).prev_sample
        s = self.cfg.n_obs_steps - 1
        return x[:, s : s + self.cfg.n_action_steps]

    def select_action(self, obs_box, obs_none, noise=None):
        """obs_*: preprocessed (normalised) observation dicts with batch size 1. Returns a (1, action_dim) tensor
        still in normalised units: pass it through the policy's postprocessor."""
        self._push("box", obs_box)
        self._push("none", obs_none)
        if not self.queue:
            self.queue.extend(self._sample(noise).transpose(0, 1))
        return self.queue.popleft()
