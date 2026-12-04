"""Training objectives. Each is an ``Objective`` returning ``(weighted_loss, metrics)``."""
from __future__ import annotations

from typing import List

from .action import ActionContrastObjective, InverseDynamicsObjective
from .base import ForwardContext, Objective
from .forecast import ForecastObjective, pinball_loss
from .jepa import LatentObjective, TeacherForcedObjective, latent_loss
from .regularizers import RegularizerObjective, covariance_loss, sigreg_loss, variance_loss
from .rl import (
    ImaginationObjective,
    PolicyObjective,
    RewardObjective,
    ValueObjective,
    gaussian_nll,
    lambda_returns,
    symexp,
    symlog,
)


def default_objectives() -> List[Objective]:
    """The standard objective stack, in the order losses (and RNG draws) are evaluated."""
    return [LatentObjective(), TeacherForcedObjective(), RegularizerObjective(), ForecastObjective(),
            RewardObjective(), ValueObjective(), PolicyObjective(), ImaginationObjective(),
            InverseDynamicsObjective(), ActionContrastObjective()]


__all__ = ["ForwardContext", "Objective", "default_objectives", "LatentObjective", "TeacherForcedObjective", "RegularizerObjective",
           "ForecastObjective", "RewardObjective", "ValueObjective", "PolicyObjective", "ImaginationObjective", "InverseDynamicsObjective",
           "ActionContrastObjective", "latent_loss",
           "variance_loss", "covariance_loss", "sigreg_loss", "pinball_loss", "gaussian_nll", "symlog",
           "symexp", "lambda_returns"]
