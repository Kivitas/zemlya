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
    z_hat_dec: Optional[torch.Tensor] = None   # predictor re-run on stop-grad z_ctx ("predictor"/"branch" modes)
    ctx_mask: Optional[torch.Tensor] = None    # (B,N) bool patch validity passed to the predictor (None = no mask)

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
    def mode(self) -> str:
        return self.cfg.decision_latent

    @property
    def route(self) -> bool:
        """Critic heads route gradients through the decision adapter (branch mode)."""
        return self.mode == "branch"

    @property
    def zh(self) -> torch.Tensor:
        """Predicted latents seen by the forecast head. Stop-grad for "detach"/"branch" (JEPA latent stays
        pure); "predictor": gradient reaches the predictor but not the encoder; "full": everywhere."""
        if self.mode == "full":
            return self.z_hat
        if self.mode == "predictor" and self.z_hat_dec is not None:
            return self.z_hat_dec
        return self.z_hat.detach()

    @property
    def zh_critic(self) -> torch.Tensor:
        """Predicted latents seen by reward/value. Branch mode feeds the (encoder-isolated) predictor
        output; ``critic.decision_latent(route=True)`` then limits the gradient to the adapter path."""
        if self.mode == "branch" and self.z_hat_dec is not None:
            return self.z_hat_dec
        return self.zh

    @property
    def zl(self) -> torch.Tensor:
        """Last context latent seen by the decode heads."""
        z = self.z_ctx[:, -1]
        return z if self.mode == "full" else z.detach()

    @property
    def zc(self) -> torch.Tensor:
        """All context latents seen by the decode heads (same stop-grad rule as :attr:`zl`)."""
        return self.z_ctx if self.mode == "full" else self.z_ctx.detach()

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
