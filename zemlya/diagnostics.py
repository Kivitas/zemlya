"""Deprecated import path (remove in 0.3): use ``zemlya.training.diagnostics`` instead."""
from .training.diagnostics import MODULES, _rows, collapse_warning, ema_gap, grad_norms, latent_stats

__all__ = ["MODULES", "_rows", "collapse_warning", "ema_gap", "grad_norms", "latent_stats"]
