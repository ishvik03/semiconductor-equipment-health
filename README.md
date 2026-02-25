# Semiconductor Equipment Health Analysis

Analyze wafer processing sensor time-series to detect abnormal equipment behavior, discover over-represented scenarios, and support root cause investigation in semiconductor manufacturing.

---

## Business Problem

### Why It Matters

In semiconductor fabs, equipment downtime and process drift directly impact yield and cost. Sensor signals (pressure, temperature, plasma conditions, etc.) collected during wafer runs reflect equipment health. **Abnormal patterns**—spikes, drift, or sudden shifts—often precede failures. Detecting and understanding these patterns early allows engineers to:

- **Prioritize investigation** — Focus on runs and conditions that matter most
- **Form hypotheses** — Link signal patterns to likely causes (wear, contamination, recipe drift)
- **Reduce unplanned downtime** — Act before yield loss or tool failure

### What We Solve

| Problem | Our Approach |
|---------|--------------|
| Which runs are abnormal? | Use pre-labeled data; derive interpretable features from raw signals |
| Why do abnormals occur? | Cluster abnormal runs by pattern; map clusters to root cause hypotheses |
| Where are abnormals concentrated? | Scenario discovery — find conditions (e.g., low spikes, low drift) where abnormals are over-represented vs baseline |
| How to act on findings? | Manufacturer report with caveats; dashboards for exploration; guidance to validate with fab data |

> **Important**: Results are **statistical patterns and hypotheses**, not confirmed root causes. Domain validation (maintenance logs, recipe data, tool context) is required before taking action.

---

## How Our Data Analysis Is Rigorous

### 1. Feature Engineering — Interpretable, Domain-Aligned

Raw signals (152 time steps per run) are transformed into features that capture *how* a run behaves:

| Category | Features | Why It Matters |
|----------|----------|----------------|
| **Shape** | mean, std, min, max, range | Basic signal behavior |
| **Spikes** | spike_count, spike_max, spike_early/mid/late | Sudden jumps → contamination, plasma instability |
| **Drift** | linear_trend, mean_shift, first/last half | Gradual change → wear, recipe drift |
| **Phases** | phase0/1/2 mean & std | Process phases (ramp, hold, cool) behave differently when abnormal |
| **Similarity** | dist_to_healthy | How far is this run from the healthy centroid? |

### 2. Technical Validation — Sanity Checks

- **Data loading & validation** — Row counts, label distribution, no NaNs
- **Feature consistency** — No duplicate columns, expected ranges (e.g., spike_count ≥ 0)
- **Clustering integrity** — Cluster sizes, no degenerate clusters

### 3. Practical Validation — Domain Checks

- **Abnormal vs normal separation** — Do key features (spike_count, dist_to_healthy, std, mean_shift) actually distinguish abnormal from normal runs?
- **Feature variance** — No constant columns; features must vary
- **Cluster meaningfulness** — Distinct profiles per cluster; no single-cluster dominance

### 4. Scenario Discovery — Statistical Enrichment

- Define scenarios from feature percentiles (e.g., low_spikes = spike_count below 25th percentile)
- Compute **abnormal rate per scenario** vs **overall baseline**
- Flag **over-represented** scenarios (e.g., 2.35× baseline) for investigation

### 5. Hypothesis Framing — Safe-to-Say Language

- Root cause outputs are framed as **hypotheses to verify**, not facts
- Manufacturer report includes disclaimers and guidance to validate with fab data
- Confidence levels (moderate, higher) reflect model certainty

---

## Approach: Calculation and Validation

### Pipeline Overview

```
Raw signals → Feature engineering → Clustering (abnormal only) → Scenario discovery → Root cause mapping → Report + Dashboards
```

### Step-by-Step

1. **Load & validate** — `features/data_loader.py`; `run_sanity_checks.py` (Step 1)
2. **Feature engineering** — `features/pipeline.py` (basic_stats, spikes, drift, phases, similarity)
3. **Clustering** — `features/clustering.py` — KMeans on abnormal runs only; normal runs → cluster -1
4. **Scenario discovery** — `analysis/scenario_discovery.py` — Percentile-based scenarios; enrichment vs baseline
5. **Root cause analysis** — `analysis/root_cause.py` — Map cluster profiles to hypotheses (spike-dominant, drift-dominant, far-flat, mild)
6. **Report generation** — `generate_manufacturer_report.py` — Markdown report with caveats
7. **Validation** — `run_sanity_checks.py` (technical), `run_practical_validation.py` (domain)

---

## How Statistics and ML Are Used

| Technique | Where | Purpose |
|-----------|-------|---------|
| **Percentiles** | Scenario definitions | Define "high" / "low" for features (e.g., 25th, 75th) |
| **Enrichment ratio** | Scenario discovery | abnormal_rate_scenario / baseline → over-representation |
| **StandardScaler** | Clustering | Normalize features before KMeans |
| **KMeans** | `features/clustering.py` | Group abnormal runs into distinct pattern types |
| **Distance to centroid** | Similarity features | `dist_to_healthy` — how far from normal |
| **Cluster profiles** | Root cause mapping | Mean feature values per cluster → hypothesis assignment |

---

## Screenshots and Visualizations

### Cluster Distribution — Abnormal Runs per Cluster

Clustering groups abnormal runs by signal pattern. Some clusters (e.g., Cluster 0) contain many more abnormal runs than others, guiding where to focus investigation.

![Cluster distribution — Abnormal runs per cluster](docs/images/cluster_distribution.png)

### Scenario Analysis — Over-Represented Conditions

Identifies scenarios where the abnormal rate is higher than the overall baseline (e.g., low_spikes at 2.35× baseline). Helps narrow down which conditions to investigate.

![Scenario Analysis — Over-represented scenarios](docs/images/scenario_analysis.png)

### Hypotheses by Cluster — Root Cause Guidance

Each cluster is mapped to a pattern (e.g., drift-dominant) and suggested investigation directions. Confidence levels and verification guidance are included.

![Hypotheses by cluster](docs/images/hypotheses_by_cluster.png)

### Abnormal Run Explorer — Signal vs Healthy Baseline

Compare a selected abnormal run against the healthy baseline to understand how it deviates.

![Abnormal Run Explorer — Signal vs healthy baseline](docs/images/abnormal_run_explorer.png)

---

## Quick Start

### Prerequisites

- Python 3.10+
- Dependencies: `pip install -r requirements.txt`

### Run the Full Pipeline

```bash
# 1. Feature engineering + clustering
python run_sanity_checks.py
python run_practical_validation.py

# 2. Scenario discovery
python run_scenario_discovery.py

# 3. Root cause analysis
python run_root_cause_analysis.py

# 4. Generate manufacturer report
python generate_manufacturer_report.py
```

### Launch the Dashboard

```bash
streamlit run dashboard.py
```

### Outputs

| File | Purpose |
|------|---------|
| `data/processed/manufacturer_report.md` | Main report for engineers |
| `data/processed/analysis_summary.json` | Machine-readable summary |
| `data/processed/scenario_definitions.json` | Scenario logic and rates |
| `data/processed/root_cause_taxonomy.json` | Cluster → hypothesis mapping |
| `data/processed/runs_with_scenarios.csv` | Per-run scenario tags |

---

## Project Structure

```
├── features/           # Feature engineering (data_loader, basic_stats, spikes, drift, phases, similarity, pipeline, clustering)
├── analysis/           # Scenario discovery, root cause mapping
├── data/raw/           # Raw wafer data
├── data/processed/     # Outputs (report, JSON, CSV)
├── docs/               # Documentation and images
├── dashboard.py        # Streamlit dashboard
├── generate_manufacturer_report.py
├── run_sanity_checks.py
├── run_practical_validation.py
├── run_scenario_discovery.py
└── run_root_cause_analysis.py
```

---

## Documentation

- [ROADMAP.md](ROADMAP.md) — Project phases and goals
- [FEATURE_ENGINEERING_STEPS.md](FEATURE_ENGINEERING_STEPS.md) — Feature design
- [SCENARIO_AND_ROOT_CAUSE.md](SCENARIO_AND_ROOT_CAUSE.md) — Scenario and root cause logic
- [docs/HOW_TO_USE_ANALYSIS.md](docs/HOW_TO_USE_ANALYSIS.md) — How to interpret and use results

---

## License

See [LICENSE](LICENSE) if applicable.
