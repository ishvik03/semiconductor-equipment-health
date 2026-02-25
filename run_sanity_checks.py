#!/usr/bin/env python3
"""
Run sanity checks for each step of feature engineering + clustering.
Usage: python run_sanity_checks.py [step]
  step: 1-8, or omit to run all
"""
import sys

def run_step1():
    """Step 1: Data loading + validation"""
    from features.data_loader import load_wafer_data, validate_wafer_data, get_data_summary
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    s = get_data_summary(X_train, y_train, X_test, y_test)
    print("✓ Step 1: Data loaded and validated")
    print(f"  Train: {s['train_rows']} runs, {s['train_abnormal']} abnormal")
    print(f"  Test:  {s['test_rows']} runs, {s['test_abnormal']} abnormal")
    return X_train, y_train, X_test, y_test

def run_step2():
    """Step 2: Basic statistical features"""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.basic_stats import compute_basic_stats
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train = compute_basic_stats(X_train)
    df_test = compute_basic_stats(X_test)
    assert df_train.shape[0] == X_train.shape[0], "Row count mismatch"
    assert df_test.shape[0] == X_test.shape[0], "Row count mismatch"
    assert "mean" in df_train.columns and "std" in df_train.columns
    print("✓ Step 2: Basic stats computed")
    print(f"  Features: {list(df_train.columns)}")
    return df_train, df_test

def run_step3():
    """Step 3: Spike features"""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.spikes import compute_spike_features
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train = compute_spike_features(X_train)
    df_test = compute_spike_features(X_test)
    assert df_train.shape[0] == X_train.shape[0]
    assert (df_train["spike_count"] >= 0).all()
    print("✓ Step 3: Spike features computed")
    print(f"  Features: {list(df_train.columns)}")
    return df_train, df_test

def run_step4():
    """Step 4: Drift features"""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.drift import compute_drift_features
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train = compute_drift_features(X_train)
    df_test = compute_drift_features(X_test)
    assert df_train.shape[0] == X_train.shape[0]
    print("✓ Step 4: Drift features computed")
    print(f"  Features: {list(df_train.columns)}")
    print(f"  linear_trend range: [{df_train['linear_trend'].min():.4f}, {df_train['linear_trend'].max():.4f}]")
    print(f"  mean_shift range: [{df_train['mean_shift'].min():.4f}, {df_train['mean_shift'].max():.4f}]")
    return df_train, df_test

def run_step5():
    """Step 5: Phase-based features"""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.phases import compute_phase_features
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train = compute_phase_features(X_train)
    df_test = compute_phase_features(X_test)
    assert df_train.shape[0] == X_train.shape[0]
    assert any("phase" in c for c in df_train.columns)
    print("✓ Step 5: Phase features computed")
    print(f"  Features: {list(df_train.columns)}")
    print(f"  Phase means (train avg): phase0={df_train['phase0_mean'].mean():.3f}, phase1={df_train['phase1_mean'].mean():.3f}, phase2={df_train['phase2_mean'].mean():.3f}")
    return df_train, df_test

def run_step6():
    """Step 6: Pattern similarity (distance to healthy centroid)"""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.similarity import compute_similarity_features
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = compute_similarity_features(X_train, y_train, X_test)
    assert (df_train["dist_to_healthy"] >= 0).all()
    # Sanity: abnormals should tend to have higher distance
    abn_dist = df_train.loc[y_train == -1, "dist_to_healthy"].mean()
    norm_dist = df_train.loc[y_train == 1, "dist_to_healthy"].mean()
    assert abn_dist > norm_dist, f"Expected abnormal dist > normal; got {abn_dist:.3f} vs {norm_dist:.3f}"
    print("✓ Step 6: Similarity features computed")
    print(f"  Mean dist (abnormal): {abn_dist:.3f}, (normal): {norm_dist:.3f}")
    return df_train, df_test

def run_step7():
    """Step 7: Full feature pipeline"""
    from features.pipeline import build_feature_dataframe
    from features.data_loader import load_wafer_data, validate_wafer_data
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
    assert df_train.shape[0] == X_train.shape[0]
    assert df_test.shape[0] == X_test.shape[0]
    assert df_train.shape[1] >= 15, "Expected at least 15 features"
    print("✓ Step 7: Full pipeline")
    print(f"  Train: {df_train.shape}, Test: {df_test.shape}")
    return df_train, df_test

def run_step8():
    """Step 8: Clustering abnormal runs"""
    from features.pipeline import build_feature_dataframe
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.clustering import cluster_abnormal_runs
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
    labels_train, labels_test, n_clusters = cluster_abnormal_runs(df_train, df_test, y_train, y_test)
    assert n_clusters >= 2, f"Expected >= 2 clusters, got {n_clusters}"
    assert len(labels_test) == len(y_test)
    print("✓ Step 8: Clustering done")
    print(f"  Found {n_clusters} clusters")
    return labels_train, labels_test

def main():
    step = int(sys.argv[1]) if len(sys.argv) > 1 else None
    steps = {1: run_step1, 2: run_step2, 3: run_step3, 4: run_step4,
             5: run_step5, 6: run_step6, 7: run_step7, 8: run_step8}
    if step:
        steps[step]()
    else:
        for i in range(1, 9):
            steps[i]()
            print()
    print("All checks passed.")

if __name__ == "__main__":
    main()
