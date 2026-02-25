#!/usr/bin/env python3
"""
Run Scenario Discovery and print results.
Usage: python run_scenario_discovery.py
"""
from pathlib import Path

import pandas as pd
from features.data_loader import load_wafer_data, validate_wafer_data
from features.pipeline import build_feature_dataframe
from analysis.scenario_discovery import (
    run_scenario_discovery,
    assign_scenarios,
    save_scenario_artifacts,
)


def main():
    print("=" * 60)
    print("SCENARIO DISCOVERY")
    print("=" * 60)

    # Load data
    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)

    # Add labels and combine (more data = better scenario estimates)
    df_train = df_train.copy()
    df_test = df_test.copy()
    df_train["label"] = y_train.values
    df_test["label"] = y_test.values
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    # Run discovery
    result = run_scenario_discovery(df_all, label_col="label", min_enrichment=1.3, min_runs=20)

    # Print
    print(f"\nBaseline abnormal rate: {result['baseline_abnormal_rate']:.2%}")
    print(f"\nOver-represented scenarios (abnormal rate > 1.3× baseline, min 20 runs):")
    print("-" * 60)
    over = result["over_represented"]
    if not over:
        print("  (None found at current thresholds. Try lower min_enrichment or min_runs.)")
    else:
        for r in over:
            print(f"  • {r['scenario']}: {r['abnormal_rate']:.1%} abnormal ({r['n_abnormal']}/{r['n_runs']} runs) — {r['enrichment']}× baseline")

    # Save
    out_dir = Path("data/processed")
    df_with_scenarios = assign_scenarios(df_all, p_low=25, p_high=75)
    save_scenario_artifacts(result, out_dir, df_with_scenarios)
    print(f"\nSaved to {out_dir}/scenario_definitions.json")

    print("\n✓ Scenario discovery complete.")


if __name__ == "__main__":
    main()
