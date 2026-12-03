"""Deprecated import path (remove in 0.3): use ``zemlya.objectives`` instead."""
from .objectives import (
                         covariance_loss,
                         gaussian_nll,
                         lambda_returns,
                         latent_loss,
                         pinball_loss,
                         sigreg_loss,
                         symexp,
                         symlog,
                         variance_loss,
)
from .objectives.regularizers import _flat

__all__ = ["covariance_loss", "gaussian_nll", "lambda_returns", "latent_loss", "pinball_loss", "sigreg_loss",
           "symexp", "symlog", "variance_loss", "_flat"]
