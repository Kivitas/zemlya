"""Datasets: a synthetic control task for smoke tests, a wrapper for logged arrays, and tabular-log windowing."""
from .arrays import ArrayDataset
from .synthetic import SyntheticControlDataset
from .tabular import WindowedDataset, from_csv, from_dataframe, from_parquet

__all__ = ["ArrayDataset", "SyntheticControlDataset", "WindowedDataset", "from_csv", "from_dataframe",
           "from_parquet"]
