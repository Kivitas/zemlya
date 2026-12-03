"""Training-health diagnostics: pure functions, no side effects on the model."""
from __future__ import annotations

from typing import Dict

import torch

MODULES = ("encoder", "predictor", "forecast_head", "critic", "policy_head")


def _rows(z: torch.Tensor, max_rows: int = 2048) -> torch.Tensor:
    z = z.detach().reshape(-1, z.shape[-1]).float()
    if z.shape[0] > max_rows:  # deterministic stride subsample (no RNG consumption)
        z = z[:: -(-z.shape[0] // max_rows)]
    return z


@torch.no_grad()
def latent_stats(z: torch.Tensor) -> Dict[str, float]:
    """z: (..., D). std_mean/std_min: per-dim std across rows. effective_rank: exp(entropy)
    of normalized singular values of the centered matrix (1 = fully collapsed, D = isotropic).
    mean_pairwise_cos: mean off-diagonal cosine similarity between rows (1 = collapsed)."""
    x = _rows(z)
    n, d = x.shape
    std = x.std(dim=0) if n > 1 else x.new_zeros(d)
    xc = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = s / s.sum().clamp_min(1e-12)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())
    u = torch.nn.functional.normalize(x, dim=-1)
    sim = u @ u.T
    cos = (sim.sum() - sim.diagonal().sum()) / max(n * (n - 1), 1)
    return {"std_mean": std.mean().item(), "std_min": std.min().item(),
            "effective_rank": erank.item(), "mean_pairwise_cos": cos.item()}


@torch.no_grad()
def ema_gap(online_encoder: torch.nn.Module, target_encoder: torch.nn.Module) -> float:
    """Relative L2 distance ||theta_online - theta_target|| / ||theta_online||."""
    num = den = 0.0
    for po, pt in zip(online_encoder.parameters(), target_encoder.parameters()):
        num += (po.detach().float() - pt.detach().float()).pow(2).sum().item()
        den += po.detach().float().pow(2).sum().item()
    return (num ** 0.5) / max(den ** 0.5, 1e-12)


def grad_norms(model: torch.nn.Module) -> Dict[str, float]:
    """Global L2 grad norm per top-level module (call after backward, before zero_grad)."""
    out = {}
    for name in MODULES:
        mod = getattr(model, name, None)
        if mod is None:
            continue
        sq = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                sq += p.grad.detach().float().pow(2).sum().item()
        out[name] = sq ** 0.5
    return out


def collapse_warning(stats: Dict[str, float], min_std: float = 0.05, min_rank: float = 2.0,
                     max_cos: float = 0.95) -> bool:
    """True if latent stats look collapsed (low spread, ~rank 1, or near-identical rows)."""
    return bool(stats["std_mean"] < min_std or stats["effective_rank"] < min_rank
                or stats["mean_pairwise_cos"] > max_cos
                or any(v != v for v in stats.values()))
