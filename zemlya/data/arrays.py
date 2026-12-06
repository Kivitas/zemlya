"""Dataset wrapper for user-supplied logged trajectories."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class ArrayDataset(Dataset):
    """context:(N,T,C) future:(N,H*P,C) [actions:(N,H*k,A)] [rewards:(N,H)] [context_mask:(N,T)] [context_actions:(N,T/P*k,A)]"""

    KEYS = ("context", "future", "actions", "rewards", "context_mask", "context_actions")

    def __init__(self, **arrays):
        self.d = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items() if k in self.KEYS}
        assert "context" in self.d and "future" in self.d

    @classmethod
    def from_npz(cls, path: str):
        z = np.load(path)
        return cls(**{k: z[k] for k in z.files})

    def __len__(self):
        return len(self.d["context"])

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.d.items()}
