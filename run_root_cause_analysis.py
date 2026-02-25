#!/usr/bin/env python3
"""
Run Root Cause Analysis and print results.
Usage: python run_root_cause_analysis.py
"""
from pathlib import Path

from features.data_loader import load_wafer_data, validate_wafer_data
from features.pipeline import build_feature_dataframe
from features.clustering import cluster_abnormal_runs
from analysis.root_cause import build_root_cause_taxonomy, save_root_cause_artifacts


def main():
    print("=" * 60)
    print("ROOT CAUSE ANALYSIS")
    print("=" * 60)

    # Load data
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
    labels_train, labels_test, n_clusters = cluster_abnormal_runs(
        df_train, df_test, y_train, y_test
    )

    # Combine train+test for taxonomy (use test for display - larger)
    df_test = df_test.copy()
    df_test["label"] = y_test.values
    df_test["cluster"] = labels_test

    taxonomy = build_root_cause_taxonomy(df_test, labels_test, label_col="label")

    # Print
    print("\nCluster → Root Cause Mapping:")
    print("-" * 60)
    for m in taxonomy["cluster_mappings"]:
        print(f"\n  Cluster {m['cluster']} ({m['n_runs']} runs)")
        print(f"    Profile: dist_to_healthy={m['profile']['mean_dist_to_healthy']:.2f}, "
              f"spike_count={m['profile']['mean_spike_count']:.2f}, "
              f"mean_shift={m['profile']['mean_mean_shift']:.4f}")
        for rc in m["root_causes"]:
            print(f"    → {rc['name']}")
            print(f"      Likely causes: {', '.join(rc['likely_causes'])}")
            print(f"      Suggested: {rc['suggested_actions'][0]}")

    # Save
    out_dir = Path("data/processed")
    save_root_cause_artifacts(taxonomy, out_dir)
    print(f"\nSaved to {out_dir}/root_cause_taxonomy.json")
    print("\n✓ Root cause analysis complete.")


if __name__ == "__main__":
    main()
