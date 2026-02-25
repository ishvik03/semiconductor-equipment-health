#!/usr/bin/env python3
"""
Generate Manufacturer-Facing Analysis Report

Produces a report with:
- Proper caveats and disclaimers
- Hypothesis language (not "root cause" as fact)
- Explanation of findings (e.g., low_spikes/low_drift)
- Confidence levels and safe-to-say recommendations

Usage:
  python generate_manufacturer_report.py

Output:
  data/processed/manufacturer_report.md
  data/processed/analysis_summary.json (with hypothesis framing)
"""
from pathlib import Path
from datetime import datetime
import json

import pandas as pd


# -----------------------------------------------------------------------------
# Caveats and disclaimers (included in every report)
# -----------------------------------------------------------------------------
DISCLAIMER = """
## ⚠️ Important Disclaimers

- **Statistical patterns only**: Conclusions are based on signal patterns. No tool, recipe, or time metadata is available.
- **No causal proof**: We observe correlations, not causes. Engineers must validate with fab data before acting.
- **Hypotheses, not facts**: All "root cause" statements are investigation hypotheses to verify.
- **Do not act solely on this**: Do not schedule maintenance or change recipes without domain validation.
"""


def load_or_run_analysis():
    """Load saved artifacts or run analysis if not present."""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.pipeline import build_feature_dataframe
    from features.clustering import cluster_abnormal_runs
    from analysis.scenario_discovery import run_scenario_discovery, assign_scenarios
    from analysis.root_cause import build_root_cause_taxonomy

    out_dir = Path("data/processed")
    scenario_path = out_dir / "scenario_definitions.json"
    taxonomy_path = out_dir / "root_cause_taxonomy.json"

    # Run if artifacts missing
    if not scenario_path.exists() or not taxonomy_path.exists():
        from analysis.scenario_discovery import save_scenario_artifacts, assign_scenarios
        from analysis.root_cause import save_root_cause_artifacts

        X_train, y_train, X_test, y_test = load_wafer_data()
        validate_wafer_data(X_train, y_train, X_test, y_test)
        df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
        df_train["label"] = y_train.values
        df_test["label"] = y_test.values
        df_all = pd.concat([df_train, df_test], ignore_index=True)

        scenario_result = run_scenario_discovery(df_all, min_enrichment=1.3, min_runs=20)
        df_with_scenarios = assign_scenarios(df_all, p_low=25, p_high=75)
        save_scenario_artifacts(scenario_result, out_dir, df_with_scenarios)

        labels_train, labels_test, _ = cluster_abnormal_runs(df_train, df_test, y_train, y_test)
        df_test = df_test.copy()
        df_test["cluster"] = labels_test
        taxonomy = build_root_cause_taxonomy(df_test, labels_test)
        save_root_cause_artifacts(taxonomy, out_dir)
        return scenario_result, taxonomy

    with open(scenario_path) as f:
        scenario_result = json.load(f)
    with open(taxonomy_path) as f:
        taxonomy = json.load(f)
    return scenario_result, taxonomy


def build_hypothesis_framed_taxonomy(taxonomy: dict) -> dict:
    """Reframe root_causes as hypotheses with confidence levels."""
    confidence_map = {
        "spike_dominant": "higher",   # Spike patterns are more interpretable
        "far_flat": "higher",        # High dist + low spikes is distinct
        "drift_dominant": "moderate", # Could be recipe or product mix
        "mild_deviation": "lower",    # Borderline cases are ambiguous
    }
    out = {"cluster_mappings": [], "hypothesis_rules": []}
    for m in taxonomy.get("cluster_mappings", []):
        new_m = {
            "cluster": m["cluster"],
            "n_runs": m["n_runs"],
            "profile": m["profile"],
            "hypotheses": [],
        }
        for rc in m.get("root_causes", []):
            conf = confidence_map.get(rc["id"], "moderate")
            new_m["hypotheses"].append({
                "pattern": rc["name"],
                "hypothesis": f"Consider investigating: {', '.join(rc['likely_causes'])}",
                "confidence": conf,
                "suggested_investigations": rc["suggested_actions"],
                "caveat": "Verify with maintenance logs, recipe data, and tool context before acting.",
            })
        out["cluster_mappings"].append(new_m)
    return out


def generate_report(scenario_result: dict, taxonomy: dict) -> str:
    """Build the full manufacturer report as markdown."""
    lines = []
    lines.append("# Equipment Health Analysis — Manufacturer Report")
    lines.append(f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")
    lines.append(DISCLAIMER)

    # 1. Executive Summary
    lines.append("\n---\n## 1. Executive Summary\n")
    baseline = scenario_result.get("baseline_abnormal_rate", 0)
    lines.append(f"- **Baseline abnormal rate**: {baseline:.1%}")
    lines.append("- **Purpose**: Identify patterns and hypotheses to guide investigation.")
    lines.append("- **Use**: Prioritize runs, form hypotheses, validate with fab data.\n")

    # 2. Scenario Discovery
    lines.append("## 2. Scenario Discovery — Where Are Abnormals Concentrated?\n")
    over = scenario_result.get("over_represented", [])
    if over:
        lines.append("| Scenario | Abnormal Rate | Enrichment vs Baseline |")
        lines.append("|----------|---------------|------------------------|")
        for r in over:
            lines.append(f"| {r['scenario']} | {r['abnormal_rate']:.1%} ({r['n_abnormal']}/{r['n_runs']}) | {r['enrichment']}× |")
        lines.append("")
        lines.append("### Interpretation\n")
        lines.append("**Observed**: Abnormals are more common when **spike count is low** and **drift (mean_shift) is low**.")
        lines.append("")
        lines.append("**Plausible explanation**: This may indicate:")
        lines.append("- Stuck or flat sensors (signal doesn't change as expected)")
        lines.append("- Missing expected dynamics (ramp/hold/cool pattern absent)")
        lines.append("- Runs that deviate from normal by being *too stable* rather than noisy")
        lines.append("")
        lines.append("**Caveat**: Interpretation depends on how abnormal labels were created. Validate against known failure modes in your fab.")
    else:
        lines.append("No scenarios met the over-representation threshold.\n")

    # 3. Cluster Hypotheses
    lines.append("\n---\n## 3. Cluster Hypotheses — Investigation Priorities\n")
    lines.append("Abnormal runs were grouped into clusters by signal pattern. Each cluster suggests different investigation directions.\n")
    lines.append("| Cluster | Runs | Pattern | Hypothesis (verify with fab data) | Confidence |")
    lines.append("|---------|------|---------|-----------------------------------|------------|")

    hypo_tax = build_hypothesis_framed_taxonomy(taxonomy)
    for m in hypo_tax["cluster_mappings"]:
        for h in m["hypotheses"]:
            hyp_short = h["hypothesis"][:50] + "…" if len(h["hypothesis"]) > 50 else h["hypothesis"]
            lines.append(f"| {m['cluster']} | {m['n_runs']} | {h['pattern']} | {hyp_short} | {h['confidence']} |")

    lines.append("")
    lines.append("### Suggested Investigations by Cluster\n")
    for m in hypo_tax["cluster_mappings"]:
        lines.append(f"**Cluster {m['cluster']}** ({m['n_runs']} runs):")
        for h in m["hypotheses"]:
            lines.append(f"- {h['hypothesis']}")
            for act in h["suggested_investigations"][:2]:
                lines.append(f"  - {act}")
            lines.append(f"  - *{h['caveat']}*")
        lines.append("")

    # 4. Safe-to-Say vs Not
    lines.append("\n---\n## 4. What You Can Safely Say vs What Requires Validation\n")
    lines.append("| Message | Safe? |")
    lines.append("|---------|-------|")
    lines.append("| Abnormals are more common when spikes and drift are low | ✓ Yes — data supports this |")
    lines.append("| This may indicate stuck or flat signals | ✓ Yes — as a hypothesis |")
    lines.append("| Cluster X is spike-dominant; consider checking chamber/plasma/sensor | ✓ Yes — as investigation suggestion |")
    lines.append("| Root cause is equipment wear | ✗ No — use 'hypothesis to investigate' |")
    lines.append("| Schedule maintenance based on this analysis alone | ✗ No — validate with domain data first |")
    lines.append("")

    # 5. Recommended Workflow
    lines.append("\n---\n## 5. Recommended Workflow for Using This Analysis\n")
    lines.append("1. **Prioritize**: Use cluster and scenario info to decide which runs to review first.")
    lines.append("2. **Hypothesize**: Use the suggested investigations as a starting checklist.")
    lines.append("3. **Validate**: Cross-check with tool logs, recipe data, maintenance records.")
    lines.append("4. **Act**: Only after domain validation, proceed with maintenance or process changes.")
    lines.append("")

    return "\n".join(lines)


def main():
    print("Generating manufacturer report...")
    scenario_result, taxonomy = load_or_run_analysis()
    report = generate_report(scenario_result, taxonomy)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "manufacturer_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Saved: {report_path}")

    hypo_tax = build_hypothesis_framed_taxonomy(taxonomy)
    summary_path = out_dir / "analysis_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "disclaimer": "Statistical patterns only. Hypotheses require domain validation.",
            "scenario_baseline_rate": scenario_result.get("baseline_abnormal_rate"),
            "over_represented_scenarios": scenario_result.get("over_represented", []),
            "cluster_hypotheses": hypo_tax["cluster_mappings"],
        }, f, indent=2)
    print(f"  Saved: {summary_path}")

    print("\n✓ Manufacturer report generated.")


if __name__ == "__main__":
    main()
