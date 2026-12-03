"""Load a checkpoint for deployment (EMA target encoder dropped)."""
from __future__ import annotations

import torch

from .config import ZemlyaConfig
from .model import Zemlya
from .world.ema import EMA_PREFIX, EMATarget

_EMA_KEY_PREFIXES = (EMA_PREFIX, "target_encoder.")


def load(path: str, device: str = "cpu", strip: bool = True) -> Zemlya:
    """Load a checkpoint, with or without EMA weights (old 'target_encoder.*' keys also accepted).

    Only EMA keys may be missing/unexpected; any other mismatch raises."""
    ck = torch.load(path, map_location=device)
    model = Zemlya(ZemlyaConfig.from_dict(ck["cfg"]))
    res = model.load_state_dict(ck["model"], strict=False)
    bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys)
           if not k.startswith(_EMA_KEY_PREFIXES)]
    if bad:
        raise RuntimeError(f"checkpoint does not match model, offending keys: {bad[:8]}")
    if any(k.startswith(EMA_PREFIX) for k in res.missing_keys):
        model.ema = EMATarget(model.encoder)      # no EMA in checkpoint: start from the online weights
    model.to(device).eval()
    return model.export_for_inference() if strip else model
