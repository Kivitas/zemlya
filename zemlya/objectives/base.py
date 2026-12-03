"""Objective interface and the shared forward-pass context."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from ..config import ZemlyaConfig


@dataclass
class ForwardContext:
    """Everything an objective may read after the encode/target/predict stage of ``Zemlya.forward``."""

    model: Any                       # the Zemlya instance (heads are read from it)
    cfg: ZemlyaConfig
    batch: Dict[str, torch.Tensor]
    z_ctx: torch.Tensor              # (B,N,D) online context latents
    z_hat: torch.Tensor              # (B,H,D) predicted future latents
    z_tgt: torch.Tensor              # (B,H,D) EMA target latents (no grad)
    x_fut: torch.Tensor              # (B,H*P,C) normalized future
    actions: torch.Tensor            # (B,H,A) real actions, or zeros in the passive regime
    has_actions: bool
    rewards: Optional[torch.Tensor] = None

    @property
    def B(self) -> int:
        return self.z_ctx.shape[0]

    @property
    def H(self) -> int:
        return self.z_hat.shape[1]

    @property
    def device(self) -> torch.device:
        return self.z_ctx.device

    @property
    def has_rewards(self) -> bool:
        return self.has_actions and self.rewards is not None

    @property
    def zh(self) -> torch.Tensor:
        """Predicted latents seen by the decode heads (stop-grad when ``cfg.decode_detach``)."""
        return self.z_hat.detach() if self.cfg.decode_detach else self.z_hat

    @property
    def zl(self) -> torch.Tensor:
        """Last context latent seen by the decode heads."""
        z = self.z_ctx[:, -1]
        return z.detach() if self.cfg.decode_detach else z

    @property
    def returns(self) -> Optional[torch.Tensor]:
        """Hindsight discounted return (B,), or None without rewards."""
        if not self.has_rewards:
            return None
        disc = self.cfg.gamma ** torch.arange(self.H, device=self.rewards.device, dtype=self.rewards.dtype)
        return (self.rewards * disc).sum(1)


class Objective:
    """A training objective. ``__call__(ctx)`` returns ``(weighted_loss, metrics)`` or ``None`` when it
    does not apply to this batch. New losses are new subclasses, not edits to ``Zemlya.forward``."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        raise NotImplementedError
