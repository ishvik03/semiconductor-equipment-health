# How to Use the Equipment Health Analysis

This document explains how the analysis works, its limitations, and how manufacturers should use the results.

---

## 1. Overview

The analysis pipeline:

1. **Feature engineering** — Extracts signal patterns (spikes, drift, variance, phase stats, distance to healthy baseline)
2. **Clustering** — Groups abnormal runs into distinct types by pattern
3. **Scenario discovery** — Finds conditions where abnormals are over-represented
4. **Root cause hypotheses** — Maps clusters to likely investigation directions
5. **Manufacturer report** — Produces a report with caveats and safe-to-say language

---

## 2. Running the Analysis

### Full pipeline (recommended)

```bash
# 1. Feature engineering + clustering
python run_sanity_checks.py
python run_practical_validation.py

# 2. Scenario discovery
python run_scenario_discovery.py

# 3. Root cause analysis
python run_root_cause_analysis.py

# 4. Generate manufacturer-facing report (with caveats)
python generate_manufacturer_report.py
```

### Output files

| File | Purpose |
|------|---------|
| `data/processed/manufacturer_report.md` | Main report for engineers — use this |
| `data/processed/analysis_summary.json` | Machine-readable summary with hypothesis framing |
| `data/processed/scenario_definitions.json` | Scenario logic and rates |
| `data/processed/root_cause_taxonomy.json` | Cluster → hypothesis mapping |
| `data/processed/runs_with_scenarios.csv` | Per-run scenario tags |

---

## 3. Data Limitations

The analysis uses **sensor time-series only**. The following are **not available**:

| Missing | Impact |
|---------|--------|
| Tool/chamber ID | Cannot separate tool-specific vs process-wide issues |
| Recipe/product | Cannot tell if abnormal is recipe-specific |
| Timestamp | Cannot see time trends or batch effects |
| Physical meaning of 152 steps | Unknown which sensor or process phase |
| How labels were created | Unknown if -1 = metrology fail, defect, or other |
| Original units | Data is normalized; absolute values not interpretable |

**Implication**: All conclusions are **statistical patterns**. They require **domain validation** before operational use.

---

## 4. Interpreting Key Findings

### Scenario: "low_spikes" and "low_drift" over-represented

**What it means**: Abnormals are more common when spike count and mean_shift are low.

**Plausible interpretation**:
- Stuck or flat sensors (signal doesn't change as expected)
- Missing expected dynamics (ramp/hold/cool pattern absent)
- Runs that deviate by being *too stable* rather than noisy

**Caveat**: Depends on how abnormal labels were created. Validate against known failure modes in your fab.

### Cluster hypotheses

| Pattern | Typical profile | Hypothesis (verify) |
|---------|-----------------|---------------------|
| Spike-dominant | High spike count, high dist | Contamination, plasma instability, sensor fault |
| Drift-dominant | High mean_shift | Equipment wear, recipe drift, conditioning |
| Far-flat | High dist, low spikes | Process shift, baseline drift, recipe variant |
| Mild deviation | Low dist, moderate spikes | Normal variation, edge case, early degradation |

---

## 5. What You Can Safely Say vs What Requires Validation

| Message | Safe? |
|---------|-------|
| "Abnormals are more common when spikes and drift are low" | ✓ Yes — data supports this |
| "This may indicate stuck or flat signals" | ✓ Yes — as a hypothesis |
| "Cluster X is spike-dominant; consider checking chamber/plasma/sensor" | ✓ Yes — as investigation suggestion |
| "Root cause is equipment wear" | ✗ No — use "hypothesis to investigate" |
| "Schedule maintenance based on this analysis alone" | ✗ No — validate with domain data first |

---

## 6. Recommended Workflow for Manufacturers

1. **Prioritize** — Use cluster and scenario info to decide which runs to review first.
2. **Hypothesize** — Use suggested investigations as a starting checklist.
3. **Validate** — Cross-check with tool logs, recipe data, maintenance records.
4. **Act** — Only after domain validation, proceed with maintenance or process changes.

---

## 7. Dashboards

Launch the interactive dashboard:

```bash
streamlit run dashboard.py
```

**Tabs:**
- **Scenario Analysis** — Over-represented scenarios, rates table
- **Root Cause Overview** — Cluster distribution, hypotheses by cluster
- **Abnormal Run Explorer** — Filter by cluster, view signal vs healthy baseline

---

## 8. Script Reference

| Script | Purpose |
|--------|---------|
| `run_sanity_checks.py` | Technical validation of feature pipeline |
| `run_practical_validation.py` | Domain validation (abnormal vs normal separation) |
| `run_scenario_discovery.py` | Find over-represented scenarios |
| `run_root_cause_analysis.py` | Map clusters to hypotheses |
| `generate_manufacturer_report.py` | Produce report with caveats and safe language |
| `streamlit run dashboard.py` | Launch interactive dashboards |

---

## 9. Extending the Analysis

- **Add metadata**: If tool ID, recipe, or timestamp become available, re-run with enriched data.
- **Adjust thresholds**: `min_enrichment` and `min_runs` in scenario discovery can be tuned.
- **Refine hypotheses**: Update `ROOT_CAUSE_RULES` in `analysis/root_cause.py` based on fab feedback.
