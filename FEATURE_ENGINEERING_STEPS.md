# Feature Engineering + Clustering — Step-by-Step Guide

Each step has a sanity check. Run incrementally to catch issues early.

## Prerequisites

```bash
pip install pandas numpy scikit-learn
```

## Run All Sanity Checks

```bash
python run_sanity_checks.py
```

Or run a single step:

```bash
python run_sanity_checks.py 1   # Step 1 only
python run_sanity_checks.py 5   # Step 5 only
```

## Step Overview

| Step | Module | What it does | Sanity check |
|------|--------|--------------|--------------|
| 1 | `data_loader` | Load train/test, validate shape/labels | No NaN, correct dims |
| 2 | `basic_stats` | mean, std, min, max, range | Row count preserved |
| 3 | `spikes` | spike_count, spike_max, spike_early/mid/late | spike_count ≥ 0 |
| 4 | `drift` | linear_trend, first/last half mean, mean_shift | Row count preserved |
| 5 | `phases` | phase0/1/2 mean & std | phase* columns present |
| 6 | `similarity` | dist_to_healthy | abnormal mean dist > normal mean dist |
| 7 | `pipeline` | Concatenate all features | ≥15 features, row count preserved |
| 8 | `clustering` | KMeans on abnormal runs only | ≥2 clusters, normal = -1 |

## Notebook

Open `notebooks/02_feature_engineering.ipynb` and run cells in order. Each section corresponds to one step.

## Practical validation (domain sense)

After all steps pass, run:

```bash
python run_practical_validation.py
```

This checks:
- **Abnormal vs normal separation** — Do abnormal runs have higher spike_count, dist_to_healthy, etc.?
- **Feature variance** — No constant columns
- **Cluster meaning** — Reasonable sizes, distinct profiles per cluster

If these pass, the features and clusters make sense for equipment health.

---

## Output

After Step 8, save processed data from the notebook:

- `data/processed/run_features_train.csv`
- `data/processed/run_features_test.csv`

Each has: all features + `label` (-1/1) + `cluster` (0..k-1 for abnormal, -1 for normal).
