#!/usr/bin/env python3
"""
Practical / domain validation — "Does this make sense for equipment health?"

Run after: python run_sanity_checks.py

Answers:
  1. Do abnormal runs look different from normal? (feature separation)
  2. Do features actually vary? (no degenerate/constant columns)
  3. Are clusters meaningful? (sizes, distinct profiles)
"""
import sys


def main():
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.pipeline import build_feature_dataframe
    from features.clustering import cluster_abnormal_runs

    print("=" * 60)
    print("PRACTICAL VALIDATION — Equipment Health Perspective")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
    labels_train, labels_test, n_clusters = cluster_abnormal_runs(
        df_train, df_test, y_train, y_test
    )

    # -------------------------------------------------------------------------
    # 1. Do abnormal runs look different from normal?
    # -------------------------------------------------------------------------
    print("\n1. ABNORMAL vs NORMAL — Do features separate them?")
    print("-" * 50)
    abn = y_train == -1
    norm = y_train == 1

    # Key features we expect to differ
    key_features = [
        "spike_count",
        "dist_to_healthy",
        "std",
        "range",
        "mean_shift",
        "spike_max_magnitude",
    ]
    # Only use features that exist
    key_features = [f for f in key_features if f in df_train.columns]

    all_good = True
    for f in key_features:
        abn_mean = df_train.loc[abn, f].mean()
        norm_mean = df_train.loc[norm, f].mean()
        diff_pct = 100 * (abn_mean - norm_mean) / (abs(norm_mean) + 1e-8)
        # We expect: abnormal has higher spike_count, dist_to_healthy, std, range, mean_shift, spike_max
        higher_for_abn = f in ("spike_count", "dist_to_healthy", "std", "range", "mean_shift", "spike_max_magnitude")
        if higher_for_abn and abn_mean > norm_mean:
            status = "✓"
        elif not higher_for_abn and abn_mean != norm_mean:
            status = "✓"
        else:
            status = "?"  # Worth a look
            if higher_for_abn and abn_mean <= norm_mean:
                all_good = False
        print(f"  {status} {f}: abnormal={abn_mean:.3f}, normal={norm_mean:.3f} (diff {diff_pct:+.0f}%)")

    if all_good:
        print("\n  → Abnormal runs are distinguishable from normal. Features are useful.")
    else:
        print("\n  → Some features don't separate as expected. Review before clustering.")

    # -------------------------------------------------------------------------
    # 2. Do features vary? (no constant columns)
    # -------------------------------------------------------------------------
    print("\n2. FEATURE VARIANCE — Do they actually vary?")
    print("-" * 50)
    constant_cols = [c for c in df_train.columns if df_train[c].std() < 1e-8]
    if constant_cols:
        print(f"  ⚠ Constant (no variance): {constant_cols}")
    else:
        print("  ✓ All features vary across runs.")

    # -------------------------------------------------------------------------
    # 3. Are clusters meaningful?
    # -------------------------------------------------------------------------
    print("\n3. CLUSTER MEANING — Are abnormal clusters distinct?")
    print("-" * 50)
    abn_mask = labels_train != -1
    cluster_counts = {}
    for c in range(n_clusters):
        n = (labels_train == c).sum()
        cluster_counts[c] = n
        status = "✓" if 5 <= n <= 500 else "⚠"
        print(f"  {status} Cluster {c}: {n} abnormal runs")

    # Check: do clusters have different feature profiles?
    print("\n  Cluster profiles (mean dist_to_healthy, spike_count):")
    for c in range(n_clusters):
        mask = labels_train == c
        if mask.sum() > 0:
            d = df_train.loc[mask, "dist_to_healthy"].mean()
            s = df_train.loc[mask, "spike_count"].mean()
            print(f"    Cluster {c}: dist_to_healthy={d:.2f}, spike_count={s:.1f}")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("  • Features separate abnormal vs normal: ", "Yes" if all_good else "Review")
    print("  • No degenerate features:              ", "Yes" if not constant_cols else "No")
    print("  • Clusters have reasonable sizes:      ", "Yes" if all(5 <= n <= 500 for n in cluster_counts.values()) else "Review")
    print("\n  → Ready for next phase (Scenario Discovery, Dashboards).")
    print()


if __name__ == "__main__":
    main()
