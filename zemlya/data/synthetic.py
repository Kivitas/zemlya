"""Synthetic regulation task for smoke tests."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticControlDataset(Dataset):
    """Noisy seasonal linear system  x' = a*x + b*u + season + noise ; reward = -x^2 - 0.05*u^2.
    A (partially random) feedback behavior policy produces the logged actions."""

    def __init__(self, size: int, context_len: int, horizon_patches: int, patch_len: int,
                 channels: int = 1, action_dim: int = 1, seed: int = 0, actions_per_patch: int = 1):
        self.size, self.T, self.H, self.P = size, context_len, horizon_patches, patch_len
        self.C, self.A, self.seed = channels, action_dim, seed
        assert patch_len % actions_per_patch == 0
        self.k = actions_per_patch          # the behavior policy re-decides every patch_len // k steps

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        T, H, P, C, A, k = self.T, self.H, self.P, self.C, self.A, self.k
        seg = P // k
        total = T + H * P
        a = rng.uniform(0.9, 0.99, size=C)
        b = rng.uniform(0.01, 0.04, size=(A, C))
        amp, per, ph = rng.uniform(0.1, 0.6, C), rng.uniform(16, 96, C), rng.uniform(0, 6.28, C)
        gain, explore = rng.uniform(0.3, 1.2), rng.uniform(0.0, 0.5)
        x = np.zeros((total, C), dtype=np.float32)
        x[0] = rng.normal(0, 1, C)
        acts = np.zeros((total // seg + 1, A), dtype=np.float32)
        for t in range(total - 1):
            if t % seg == 0:
                u = -gain * x[t].mean() * np.ones(A) + explore * rng.normal(0, 1, A)
                acts[t // seg] = np.clip(u, -1, 1)
            u = acts[t // seg]
            season = amp * np.sin(2 * np.pi * t / per + ph)
            x[t + 1] = a * x[t] + u @ b + 0.05 * season + 0.03 * rng.normal(0, 1, C)
        n_ctx = T // P
        fut_acts = acts[n_ctx * k:n_ctx * k + H * k]                      # (H*k,A)
        fut = x[T:]
        r = np.array([
            -(fut[h * P:(h + 1) * P] ** 2).mean() - 0.05 * (fut_acts[h * k:(h + 1) * k] ** 2).mean() for h in range(H)
        ], dtype=np.float32)
        return {
            "context": torch.from_numpy(x[:T]),
            "future": torch.from_numpy(fut),
            "actions": torch.from_numpy(fut_acts.copy()),
            "rewards": torch.from_numpy(r),
        }
