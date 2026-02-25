"""
Step 1: Data loading and validation.
Single responsibility: load wafer data and run sanity checks.
"""
from pathlib import Path
import pandas as pd
import numpy as np

# Paths (relative to project root)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
TRAIN_PATH = DATA_DIR / "Wafer_TRAIN.txt"
TEST_PATH = DATA_DIR / "Wafer_TEST.txt"

# Constants (from data schema)
EXPECTED_N_TIMESTEPS = 152
EXPECTED_LABELS = {-1, 1}  # -1 = abnormal, 1 = normal


def load_wafer_data(train_path=None, test_path=None):
    """
    Load train and test wafer data.
    Returns (X_train, y_train, X_test, y_test) as DataFrames/Series.
    """
    train_path = train_path or TRAIN_PATH
    test_path = test_path or TEST_PATH

    train = pd.read_csv(train_path, header=None)
    test = pd.read_csv(test_path, header=None)

    X_train = train.iloc[:, 1:]
    y_train = train.iloc[:, 0]
    X_test = test.iloc[:, 1:]
    y_test = test.iloc[:, 0]

    return X_train, y_train, X_test, y_test


def validate_wafer_data(X_train, y_train, X_test, y_test):
    """
    Run sanity checks on loaded data.
    Raises AssertionError if any check fails.
    """
    # 1. Shape: correct number of columns (time steps)
    assert X_train.shape[1] == EXPECTED_N_TIMESTEPS, (
        f"Train: expected {EXPECTED_N_TIMESTEPS} time steps, got {X_train.shape[1]}"
    )
    assert X_test.shape[1] == EXPECTED_N_TIMESTEPS, (
        f"Test: expected {EXPECTED_N_TIMESTEPS} time steps, got {X_test.shape[1]}"
    )

    # 2. Labels: only -1 and 1
    train_labels = set(y_train.unique())
    test_labels = set(y_test.unique())
    assert train_labels <= EXPECTED_LABELS, f"Train has unexpected labels: {train_labels}"
    assert test_labels <= EXPECTED_LABELS, f"Test has unexpected labels: {test_labels}"

    # 3. No NaN in signals
    assert not X_train.isna().any().any(), "Train has NaN values"
    assert not X_test.isna().any().any(), "Test has NaN values"

    # 4. Numeric dtypes
    assert X_train.dtypes.apply(lambda d: np.issubdtype(d, np.number)).all(), "Train has non-numeric columns"
    assert X_test.dtypes.apply(lambda d: np.issubdtype(d, np.number)).all(), "Test has non-numeric columns"

    # 5. Reasonable value range (normalized data typically -5 to 5)
    for name, X in [("train", X_train), ("test", X_test)]:
        vmin, vmax = X.values.min(), X.values.max()
        assert -20 < vmin < 20, f"{name}: min value {vmin} out of expected range"
        assert -20 < vmax < 20, f"{name}: max value {vmax} out of expected range"

    return True


def get_data_summary(X_train, y_train, X_test, y_test):
    """Return a dict with basic stats for logging."""
    n_abnormal_train = (y_train == -1).sum()
    n_abnormal_test = (y_test == -1).sum()
    return {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "n_timesteps": X_train.shape[1],
        "train_abnormal": int(n_abnormal_train),
        "train_normal": int((y_train == 1).sum()),
        "test_abnormal": int(n_abnormal_test),
        "test_normal": int((y_test == 1).sum()),
    }


if __name__ == "__main__":
    # Sanity check: load and validate
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    summary = get_data_summary(X_train, y_train, X_test, y_test)
    print("✓ Data loaded and validated successfully")
    for k, v in summary.items():
        print(f"  {k}: {v}")
