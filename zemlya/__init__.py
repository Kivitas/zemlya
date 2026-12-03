"""Zemlya: a JEPA-style latent decision & prediction architecture for small models."""
from .config import PRESETS, ZemlyaConfig
from .model import Zemlya
from .planning import plan

__all__ = ["Zemlya", "ZemlyaConfig", "PRESETS", "plan"]
__version__ = "0.1.0"
