"""
Step 5: Phase-based features.
Split time series into 3 phases (early, mid, late) and compute stats per phase.
"""
import numpy as np
import pandas as pd


def compute_phase_features(X: pd.DataFrame, n_phases: int = 3) -> pd.DataFrame:
    """
    Split into n_phases segments and compute mean + std per phase.
    Returns: phase0_mean, phase0_std, phase1_mean, phase1_std, ...
    """
    arr = np.asarray(X)
    n = arr.shape[1]
    chunk_size = n // n_phases

    out = {}
    for i in range(n_phases):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < n_phases - 1 else n
        seg = arr[:, start:end]
        out[f"phase{i}_mean"] = np.mean(seg, axis=1)
        out[f"phase{i}_std"] = np.std(seg, axis=1)

    return pd.DataFrame(out, index=X.index)
