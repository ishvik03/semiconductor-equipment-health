"""
Step 4: Drift features.
Detect gradual drift (trend) over the time series.
"""
import numpy as np
import pandas as pd


def compute_drift_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute drift-related features:
    - linear_trend: slope of linear regression (y = arr, x = 0..n-1)
    - first_half_mean, last_half_mean: mean of first/last half
    - mean_shift: last_half_mean - first_half_mean
    """
    arr = np.asarray(X)
    n = arr.shape[1]
    x = np.arange(n, dtype=float)

    # Linear trend: slope = cov(x,y) / var(x)
    x_centered = x - x.mean()
    mean_arr = np.mean(arr, axis=1, keepdims=True)
    arr_centered = arr - mean_arr
    cov_xy = np.mean(x_centered * arr_centered, axis=1)
    var_x = np.var(x)
    slope = cov_xy / var_x if var_x > 0 else np.zeros(arr.shape[0])

    half = n // 2
    first_half_mean = np.mean(arr[:, :half], axis=1)
    last_half_mean = np.mean(arr[:, half:], axis=1)
    mean_shift = last_half_mean - first_half_mean

    return pd.DataFrame({
        "linear_trend": slope,
        "first_half_mean": first_half_mean,
        "last_half_mean": last_half_mean,
        "mean_shift": mean_shift,
    }, index=X.index)
