"""Decision/prediction heads that read latents (never raw inputs)."""
from .critic import CriticHead
from .forecast import ForecastHead
from .policy import PolicyHead

__all__ = ["CriticHead", "ForecastHead", "PolicyHead"]
