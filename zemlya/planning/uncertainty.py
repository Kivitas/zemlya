"""Uncertainty signals used to decide which rows of a batch deserve search in ``decide(mode='auto')``.

All signals are (B,) tensors, larger = less trustworthy model / more likely that search pays off:

  ensemble      critic-ensemble std of the return of the policy plan (the default, computed by ``act``)
  consistency   std of the policy plan's score under small perturbations of the context (predictor/encoder
                self-consistency; dropout-free)
  latent_error  one-step latent prediction error on the *observed past*: predict the last patch's latent from the
                preceding context with the policy's first action and compare with the encoding of the full context

They are cheap relative to CEM (consistency: ``draws`` extra encoder+predictor passes)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from .score import cast_context
from .score import score as score_actions

if TYPE_CHECKING:  # pragma: no cover
    from ..model import Zemlya

SIGNALS = ("ensemble", "consistency", "latent_error")


@torch.no_grad()
def consistency(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor], plan: torch.Tensor, *,
                draws: int = 8, sigma: float = 0.05, pessimism: float = 0.0,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Std over ``draws`` context perturbations (noise = sigma * per-row context std) of the plan's score."""
    B = context.shape[0]
    ctx = context.float().repeat_interleave(draws, 0)
    sd = context.float().std(1, keepdim=True).clamp(min=1e-5).repeat_interleave(draws, 0)
    ctx = ctx + sigma * sd * torch.randn(ctx.shape, generator=generator)
    m = None if mask is None else mask.repeat_interleave(draws, 0)
    z, _, pm = model.encode(cast_context(model, ctx), m, return_mask=True)
    s = score_actions(model, z, plan.repeat_interleave(draws, 0), pessimism=pessimism, ctx_mask=pm)
    return s.view(B, draws).std(1, unbiased=False)


@torch.no_grad()
def latent_error(model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor], plan: torch.Tensor
                 ) -> torch.Tensor:
    """Layer-normed MSE between the predicted and the encoded latent of the context's last patch."""
    P = model.cfg.patch_len
    if context.shape[1] < 2 * P:
        return torch.zeros(context.shape[0])
    ctx = cast_context(model, context)
    z_full, _, _ = model.encode(ctx, mask, return_mask=True)
    m_tr = None if mask is None else mask[:, :-P]
    z_tr, _, pm = model.encode(ctx[:, :-P], m_tr, return_mask=True)
    zh = model.imagine(z_tr, plan[:, :1].to(z_tr.dtype), pm)[:, 0]          # first predicted patch latent
    zt = z_full[:, -1]
    d = z_tr.shape[-1:]
    return (F.layer_norm(zh.float(), d) - F.layer_norm(zt.float(), d)).pow(2).mean(-1)


def signal(name: str, model: "Zemlya", context: torch.Tensor, mask: Optional[torch.Tensor], out: dict, **kw
           ) -> torch.Tensor:
    """Selection signal for the rows of ``out`` (the policy-mode result of ``act``)."""
    if name == "ensemble":
        return out["uncertainty"]
    if name == "consistency":
        return consistency(model, context, mask, out["plan"], **kw)
    if name == "latent_error":
        return latent_error(model, context, mask, out["plan"])
    raise ValueError(f"unknown uncertainty signal {name!r}; choose from {SIGNALS}")
