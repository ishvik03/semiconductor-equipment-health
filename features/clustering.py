"""
Step 8: Clustering abnormal runs.
Cluster only abnormal runs; assign normal runs to a special "cluster -1" or "normal".
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# Normal runs get this cluster label (not clustered)
CLUSTER_NORMAL = -1


def cluster_abnormal_runs(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    n_clusters: int = 4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Cluster abnormal runs only. Normal runs get CLUSTER_NORMAL.
    Returns: (labels_train, labels_test, n_clusters)
    """
    abn_train = (y_train == -1).values
    abn_test = (y_test == -1).values

    # Fit scaler on all data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train)
    X_test_scaled = scaler.transform(df_test)

    # Fit KMeans on abnormal train runs only
    X_abn = X_train_scaled[abn_train]
    if X_abn.shape[0] < n_clusters:
        n_clusters = max(2, X_abn.shape[0] // 2)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    kmeans.fit(X_abn)

    # Assign train labels
    labels_train = np.full(len(y_train), CLUSTER_NORMAL, dtype=int)
    labels_train[abn_train] = kmeans.labels_

    # Assign test labels: use fitted model to predict
    labels_test = np.full(len(y_test), CLUSTER_NORMAL, dtype=int)
    if abn_test.any():
        labels_test[abn_test] = kmeans.predict(X_test_scaled[abn_test])

    return labels_train, labels_test, n_clusters
