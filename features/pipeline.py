"""
Step 7: Full feature pipeline.
Combines all feature modules into a single DataFrame.
"""
import pandas as pd

from .basic_stats import compute_basic_stats
from .spikes import compute_spike_features
from .drift import compute_drift_features
from .phases import compute_phase_features
from .similarity import compute_similarity_features


def build_feature_dataframe(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build full feature DataFrame for train and test.
    Concatenates all feature groups. Index preserved.
    """
    dfs_train = [
        compute_basic_stats(X_train),
        compute_spike_features(X_train),
        compute_drift_features(X_train),
        compute_phase_features(X_train),
    ]
    sim_train, sim_test = compute_similarity_features(X_train, y_train, X_test)
    dfs_train.append(sim_train)

    dfs_test = [
        compute_basic_stats(X_test),
        compute_spike_features(X_test),
        compute_drift_features(X_test),
        compute_phase_features(X_test),
    ]
    dfs_test.append(sim_test)

    df_train = pd.concat(dfs_train, axis=1)
    df_test = pd.concat(dfs_test, axis=1)

    # Ensure no duplicate columns
    df_train = df_train.loc[:, ~df_train.columns.duplicated()]
    df_test = df_test.loc[:, ~df_test.columns.duplicated()]

    return df_train, df_test
