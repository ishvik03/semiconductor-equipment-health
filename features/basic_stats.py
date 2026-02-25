"""
Step 2: Basic statistical features.
Simple aggregates over the full time series.
"""
import numpy as np
import pandas as pd


def compute_basic_stats(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute basic statistical features for each run (row).
    X: (n_runs, n_timesteps)
    Returns: DataFrame with columns mean, std, min, max, range
    """
    arr = np.asarray(X)
    return pd.DataFrame({
        "mean": np.mean(arr, axis=1),
        "std": np.std(arr, axis=1),
        "min": np.min(arr, axis=1),
        "max": np.max(arr, axis=1),
        "range": np.ptp(arr, axis=1),  # max - min
    }, index=X.index)
