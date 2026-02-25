"""
Scenario Discovery — Find conditions where abnormals are over-represented.

Step 1: Define scenarios from feature bins (e.g., high drift, low variance)
Step 2: Assign each run to scenarios
Step 3: Compute abnormal rate per scenario vs baseline
Step 4: Identify over-represented scenarios
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# Default scenario definitions: feature + percentile threshold
# "high_X" = value > 75th percentile, "low_X" = value < 25th percentile
DEFAULT_SCENARIO_FEATURES = [
    ("mean_shift", "high", "high_drift"),       # high mean_shift = drift from first to last half
    ("mean_shift", "low", "low_drift"),
    ("std", "high", "high_variance"),
    ("std", "low", "low_variance"),
    ("spike_count", "high", "high_spikes"),
    ("spike_count", "low", "low_spikes"),
    ("dist_to_healthy", "high", "far_from_healthy"),
    ("dist_to_healthy", "low", "close_to_healthy"),
    ("phase1_std", "high", "phase1_unstable"),  # middle phase instability
    ("phase2_std", "high", "phase2_unstable"), # late phase instability
]


def _get_percentiles(df: pd.DataFrame, percentile: float = 50) -> dict[str, float]:
    """Compute percentile thresholds for each feature used in scenarios."""
    thresholds = {}
    for feat, _, _ in DEFAULT_SCENARIO_FEATURES:
        if feat in df.columns and feat not in thresholds:
            thresholds[feat] = float(np.percentile(df[feat].dropna(), percentile))
    return thresholds


def assign_scenarios(
    df: pd.DataFrame,
    p_low: float = 25,
    p_high: float = 75,
) -> pd.DataFrame:
    """
    Assign scenario tags to each run based on feature percentiles.
    Returns df with new column 'scenarios' (list of scenario names).
    """
    df = df.copy()
    scenarios_per_run = []

    for feat, direction, scenario_name in DEFAULT_SCENARIO_FEATURES:
        if feat not in df.columns:
            continue
        vals = df[feat].values
        p_lo = np.percentile(vals, p_low)
        p_hi = np.percentile(vals, p_high)

        if direction == "high":
            mask = vals > p_hi
        else:
            mask = vals < p_lo

        for i in range(len(df)):
            if i >= len(scenarios_per_run):
                scenarios_per_run.append([])
            if mask[i]:
                scenarios_per_run[i].append(scenario_name)

    df["scenarios"] = scenarios_per_run
    return df


def compute_scenario_rates(
    df: pd.DataFrame,
    label_col: str = "label",
    scenario_col: str = "scenarios",
) -> pd.DataFrame:
    """
    For each scenario, compute: n_runs, n_abnormal, abnormal_rate.
    Also compute baseline (overall) abnormal rate.
    """
    abn = (df[label_col] == -1).values
    baseline_rate = abn.mean()

    rows = []
    all_scenarios = set()
    for sc_list in df[scenario_col]:
        all_scenarios.update(sc_list)

    for sc in sorted(all_scenarios):
        mask = np.array([sc in s for s in df[scenario_col]])
        n = mask.sum()
        n_abn = (abn & mask).sum()
        rate = n_abn / n if n > 0 else 0
        rows.append({
            "scenario": sc,
            "n_runs": int(n),
            "n_abnormal": int(n_abn),
            "abnormal_rate": round(rate, 4),
            "baseline_rate": round(baseline_rate, 4),
            "enrichment": round(rate / baseline_rate, 2) if baseline_rate > 0 else 0,
        })

    return pd.DataFrame(rows), baseline_rate


def find_over_represented(
    rates_df: pd.DataFrame,
    min_enrichment: float = 1.5,
    min_runs: int = 10,
) -> pd.DataFrame:
    """
    Filter to scenarios where abnormal rate is >= min_enrichment × baseline.
    """
    mask = (
        (rates_df["enrichment"] >= min_enrichment) &
        (rates_df["n_runs"] >= min_runs)
    )
    return rates_df[mask].sort_values("enrichment", ascending=False)


def run_scenario_discovery(
    df: pd.DataFrame,
    label_col: str = "label",
    min_enrichment: float = 1.5,
    min_runs: int = 10,
) -> dict:
    """
    Full pipeline: assign scenarios, compute rates, find over-represented.
    Returns dict with scenario_definitions, rates, over_represented, baseline_rate.
    """
    df = assign_scenarios(df, p_low=25, p_high=75)
    rates_df, baseline_rate = compute_scenario_rates(df, label_col=label_col)
    over_rep = find_over_represented(rates_df, min_enrichment, min_runs)

    scenario_definitions = [
        {"feature": f, "direction": d, "name": n}
        for f, d, n in DEFAULT_SCENARIO_FEATURES
    ]

    return {
        "scenario_definitions": scenario_definitions,
        "baseline_abnormal_rate": round(baseline_rate, 4),
        "all_rates": rates_df.to_dict(orient="records"),
        "over_represented": over_rep.to_dict(orient="records"),
        "percentiles_used": {"p_low": 25, "p_high": 75},
    }


def save_scenario_artifacts(
    result: dict,
    out_dir: Path,
    df_with_scenarios: Optional[pd.DataFrame] = None,
) -> None:
    """Save scenario_definitions.json and optionally enriched run data."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "scenario_definitions.json", "w") as f:
        json.dump(result, f, indent=2)

    if df_with_scenarios is not None:
        # Flatten scenarios to string for CSV
        df_flat = df_with_scenarios.copy()
        df_flat["scenarios"] = df_flat["scenarios"].apply(lambda x: "|".join(x) if x else "")
        df_flat.to_csv(out_dir / "runs_with_scenarios.csv", index=False)
