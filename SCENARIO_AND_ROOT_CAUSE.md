# Scenario Discovery & Root Cause Analysis

Run after feature engineering + clustering.

## Generate Manufacturer Report (Recommended)

Produces a report with caveats, hypothesis language, and safe-to-say recommendations:

```bash
python generate_manufacturer_report.py
```

**Output**: `data/processed/manufacturer_report.md` — use this for sharing with engineers.

See `docs/HOW_TO_USE_ANALYSIS.md` for full documentation.

---

## Step 1: Scenario Discovery

Find conditions where abnormal runs are over-represented.

```bash
python run_scenario_discovery.py
```

**What it does:**
- Defines scenarios from feature bins (e.g., high drift = mean_shift > 75th percentile)
- Assigns each run to scenarios
- Computes abnormal rate per scenario vs baseline
- Identifies over-represented scenarios (e.g., 2× baseline)

**Output:**
- `data/processed/scenario_definitions.json` — definitions, rates, over-represented list
- `data/processed/runs_with_scenarios.csv` — runs with scenario tags

---

## Step 2: Root Cause Analysis

Map abnormal clusters to likely root causes.

```bash
python run_root_cause_analysis.py
```

**What it does:**
- Uses cluster profiles (dist_to_healthy, spike_count, mean_shift)
- Assigns root cause hypotheses per cluster (spike-dominant, drift-dominant, far-flat, mild)
- Saves taxonomy with suggested actions

**Output:**
- `data/processed/root_cause_taxonomy.json` — cluster → root cause mapping

---

## Summary

| Step | Command | Artifact |
|------|---------|----------|
| Scenario Discovery | `python run_scenario_discovery.py` | scenario_definitions.json |
| Root Cause Analysis | `python run_root_cause_analysis.py` | root_cause_taxonomy.json |

Use these artifacts for dashboards and mitigation strategies.
