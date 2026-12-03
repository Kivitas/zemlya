"""World-model components: latent predictor and EMA target."""
from .ema import EMA_PREFIX, EMATarget
from .predictor import LatentPredictor

__all__ = ["EMA_PREFIX", "EMATarget", "LatentPredictor"]
