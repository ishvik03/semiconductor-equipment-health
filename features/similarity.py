"""
Step 6: Pattern similarity features.
Distance to healthy centroid (how far is this run from "normal"?).
"""
import numpy as np
import pandas as pd


def compute_similarity_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
):
    """
    Compute Euclidean distance to healthy (mean of normal) centroid.
    Uses raw signal values (no scaling) for interpretability.
    """
    train_arr = np.asarray(X_train)
    test_arr = np.asarray(X_test)

    healthy_mask = (y_train == 1).values
    healthy_centroid = np.mean(train_arr[healthy_mask], axis=0)

    def dist_to_centroid(arr: np.ndarray) -> np.ndarray:
        diff = arr - healthy_centroid
        return np.sqrt(np.sum(diff ** 2, axis=1))

    df_train = pd.DataFrame({
        "dist_to_healthy": dist_to_centroid(train_arr),
    }, index=X_train.index)

    df_test = pd.DataFrame({
        "dist_to_healthy": dist_to_centroid(test_arr),
    }, index=X_test.index)

    return df_train, df_test
