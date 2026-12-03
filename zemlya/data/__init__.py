"""Datasets: a synthetic control task for smoke tests and a wrapper for logged arrays."""
from .arrays import ArrayDataset
from .synthetic import SyntheticControlDataset

__all__ = ["ArrayDataset", "SyntheticControlDataset"]
