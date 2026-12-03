"""Deprecated import path (remove in 0.3): use ``zemlya.encoding`` instead."""
from .encoding import ContextEncoder, Stats, normalize, patch_validity, patchify

__all__ = ["ContextEncoder", "Stats", "normalize", "patch_validity", "patchify"]
