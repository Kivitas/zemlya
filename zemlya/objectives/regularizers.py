"""Anti-collapse regularizers: VICReg variance/covariance and SIGReg."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .base import ForwardContext, Objective


def _flat(z: torch.Tensor, max_rows: int = 4096) -> torch.Tensor:
    z = z.reshape(-1, z.shape[-1]).float()
    if z.shape[0] > max_rows:
        z = z[torch.randperm(z.shape[0], device=z.device)[:max_rows]]
    return z


def variance_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """VICReg variance term: keep each latent dim's std above gamma (prevents collapse)."""
    z = _flat(z)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return F.relu(gamma - std).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """VICReg covariance term: decorrelate latent dims (prevents dimensional collapse)."""
    z = _flat(z)
    z = z - z.mean(0, keepdim=True)
    n, d = z.shape
    cov = (z.T @ z) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / d


def sigreg_loss(z: torch.Tensor, n_proj: int = 256, n_t: int = 17, t_max: float = 5.0) -> torch.Tensor:
    """Sketched isotropic-Gaussian regularizer (LeJEPA/LeWM-style): compare the empirical
    characteristic function of random 1-D projections with that of N(0,1) (Epps-Pulley)."""
    z = _flat(z, 1024)
    d = z.shape[-1]
    a = torch.randn(d, n_proj, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(-t_max, t_max, n_t, device=z.device)
    xt = (z @ a).unsqueeze(-1) * t                              # (n,K,T)
    err = (xt.cos().mean(0) - torch.exp(-t ** 2 / 2)) ** 2 + xt.sin().mean(0) ** 2
    return torch.trapezoid(err * torch.exp(-t ** 2 / 2), t, dim=-1).mean()


class RegularizerObjective(Objective):
    """Anti-collapse term on context and predicted latents: VICReg (var + cov) or SIGReg per ``cfg.regularizer``."""

    def __call__(self, ctx: ForwardContext) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        cfg = ctx.cfg
        if cfg.regularizer == "sigreg":
            sig = sigreg_loss(ctx.z_ctx) + sigreg_loss(ctx.z_hat)
            return cfg.w_sigreg * sig, {"sigreg": sig}
        var = variance_loss(ctx.z_ctx) + variance_loss(ctx.z_hat)
        cov = covariance_loss(ctx.z_ctx) + covariance_loss(ctx.z_hat)
        return cfg.w_var * var + cfg.w_cov * cov, {"var": var, "cov": cov}
