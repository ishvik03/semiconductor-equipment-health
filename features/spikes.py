"""
Step 3: Spike detection features.
Identify sudden jumps in the signal that may indicate anomalies.
"""
import numpy as np
import pandas as pd


def _first_order_diff(arr: np.ndarray) -> np.ndarray:
    """Difference between consecutive time steps."""
    return np.diff(arr, axis=1)


def compute_spike_features(X: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """
    Detect spikes: points where |diff| exceeds threshold * std of the run.
    Returns: spike_count, spike_max_magnitude, spike_location_early/mid/late
    """
    arr = np.asarray(X)
    diff = np.abs(_first_order_diff(arr))
    run_std = np.std(arr, axis=1, keepdims=True)
    run_std = np.where(run_std < 1e-8, 1.0, run_std)  # avoid div by zero
    is_spike = diff > (threshold * run_std)

    n_t = arr.shape[1]
    third = n_t // 3

    spike_count = np.sum(is_spike, axis=1)
    spike_magnitudes = np.where(is_spike, diff, 0)
    spike_max = np.max(spike_magnitudes, axis=1)

    # Location: which third has most spikes?
    early = np.sum(is_spike[:, :third], axis=1)
    mid = np.sum(is_spike[:, third : 2 * third], axis=1)
    late = np.sum(is_spike[:, 2 * third :], axis=1)

    return pd.DataFrame({
        "spike_count": spike_count,
        "spike_max_magnitude": spike_max,
        "spike_early": early,
        "spike_mid": mid,
        "spike_late": late,
    }, index=X.index)
