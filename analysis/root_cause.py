"""
Root Cause Analysis — Map clusters to likely root causes.

Uses cluster profiles (mean dist_to_healthy, spike_count, drift, etc.)
to assign actionable root cause hypotheses per cluster.
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# Root cause taxonomy: cluster profile patterns → likely causes
ROOT_CAUSE_RULES = [
    {
        "id": "spike_dominant",
        "name": "Spike-dominant anomaly",
        "description": "High spike count, high dist_to_healthy. Sudden jumps in signal.",
        "indicators": ["high spike_count", "high dist_to_healthy"],
        "likely_causes": ["Contamination", "Plasma instability", "Sensor fault"],
        "suggested_actions": ["Check chamber clean status", "Review plasma recipe", "Verify sensor calibration"],
    },
    {
        "id": "drift_dominant",
        "name": "Drift-dominant anomaly",
        "description": "High mean_shift or linear_trend, gradual change over time.",
        "indicators": ["high mean_shift", "high |linear_trend|"],
        "likely_causes": ["Equipment wear", "Recipe drift", "Chamber conditioning"],
        "suggested_actions": ["Schedule preventive maintenance", "Verify recipe parameters", "Extend conditioning"],
    },
    {
        "id": "far_flat",
        "name": "Far from healthy but flat",
        "description": "High dist_to_healthy, low spike count. Deviates from baseline without sharp spikes.",
        "indicators": ["high dist_to_healthy", "low spike_count"],
        "likely_causes": ["Process shift", "Baseline drift", "Different recipe variant"],
        "suggested_actions": ["Compare to recent baseline", "Check recipe version", "Review process limits"],
    },
    {
        "id": "mild_deviation",
        "name": "Mild / borderline deviation",
        "description": "Lower dist_to_healthy, moderate features. Close to normal but flagged.",
        "indicators": ["low dist_to_healthy", "moderate spike_count"],
        "likely_causes": ["Normal variation", "Edge case", "Early degradation"],
        "suggested_actions": ["Monitor trend", "Compare to similar runs", "Consider tightening limits"],
    },
]


def compute_cluster_profiles(
    df: pd.DataFrame,
    labels: np.ndarray,
    label_col: str = "label",
    cluster_normal: int = -1,
) -> pd.DataFrame:
    """
    Compute mean feature values per cluster (abnormal clusters only).
    """
    abn_mask = (df[label_col] == -1).values
    cluster_mask = (labels != cluster_normal) & abn_mask

    feature_cols = [c for c in df.columns if c not in (label_col, "scenarios", "cluster")]
    rows = []

    for c in sorted(set(labels)):
        if c == cluster_normal:
            continue
        mask = (labels == c) & abn_mask
        if mask.sum() == 0:
            continue
        row = {"cluster": c, "n_runs": int(mask.sum())}
        for f in feature_cols:
            if f in df.columns:
                row[f"mean_{f}"] = float(df.loc[mask, f].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def assign_root_cause_to_cluster(
    cluster_id: int,
    profiles_df: pd.DataFrame,
) -> dict:
    """
    Assign root cause(s) to a cluster based on its profile.
    Uses simple rules: compare cluster means to overall abnormal means.
    """
    row = profiles_df[profiles_df["cluster"] == cluster_id]
    if row.empty:
        return {"cluster": cluster_id, "root_causes": [], "reason": "No profile"}

    row = row.iloc[0]
    causes = []

    # Compare to median of other clusters for relative ranking
    dist = row.get("mean_dist_to_healthy", 0)
    spike = row.get("mean_spike_count", 0)
    drift = row.get("mean_mean_shift", 0)

    # Simple heuristic assignment (order matters: most specific first)
    if spike > 2.0 and dist > 12:
        causes.append(ROOT_CAUSE_RULES[0])  # spike_dominant
    elif dist > 13 and spike < 1.0:
        causes.append(ROOT_CAUSE_RULES[2])  # far_flat (high dist, low spikes)
    elif abs(drift) > 0.4:
        causes.append(ROOT_CAUSE_RULES[1])  # drift_dominant
    else:
        causes.append(ROOT_CAUSE_RULES[3])  # mild_deviation

    return {
        "cluster": cluster_id,
        "n_runs": int(row["n_runs"]),
        "profile": {
            "mean_dist_to_healthy": round(dist, 2),
            "mean_spike_count": round(spike, 2),
            "mean_mean_shift": round(drift, 4),
        },
        "root_causes": [{"id": c["id"], "name": c["name"], "likely_causes": c["likely_causes"], "suggested_actions": c["suggested_actions"]} for c in causes],
    }


def build_root_cause_taxonomy(
    df: pd.DataFrame,
    labels: np.ndarray,
    label_col: str = "label",
) -> dict:
    """
    Build full taxonomy: cluster → root cause mapping.
    """
    profiles = compute_cluster_profiles(df, labels, label_col=label_col)
    taxonomy = {
        "root_cause_rules": ROOT_CAUSE_RULES,
        "cluster_mappings": [],
    }

    for c in profiles["cluster"].unique():
        mapping = assign_root_cause_to_cluster(int(c), profiles)
        taxonomy["cluster_mappings"].append(mapping)

    return taxonomy


def save_root_cause_artifacts(taxonomy: dict, out_dir: Path) -> None:
    """Save root_cause_taxonomy.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "root_cause_taxonomy.json", "w") as f:
        json.dump(taxonomy, f, indent=2)
