# Equipment Health Analysis — Manufacturer Report

*Generated: 2026-02-25 17:55*


## ⚠️ Important Disclaimers

- **Statistical patterns only**: Conclusions are based on signal patterns. No tool, recipe, or time metadata is available.
- **No causal proof**: We observe correlations, not causes. Engineers must validate with fab data before acting.
- **Hypotheses, not facts**: All "root cause" statements are investigation hypotheses to verify.
- **Do not act solely on this**: Do not schedule maintenance or change recipes without domain validation.


---
## 1. Executive Summary

- **Baseline abnormal rate**: 10.6%
- **Purpose**: Identify patterns and hypotheses to guide investigation.
- **Use**: Prioritize runs, form hypotheses, validate with fab data.

## 2. Scenario Discovery — Where Are Abnormals Concentrated?

| Scenario | Abnormal Rate | Enrichment vs Baseline |
|----------|---------------|------------------------|
| low_spikes | 25.0% (321/1283) | 2.35× |
| low_drift | 23.9% (428/1791) | 2.25× |

### Interpretation

**Observed**: Abnormals are more common when **spike count is low** and **drift (mean_shift) is low**.

**Plausible explanation**: This may indicate:
- Stuck or flat sensors (signal doesn't change as expected)
- Missing expected dynamics (ramp/hold/cool pattern absent)
- Runs that deviate from normal by being *too stable* rather than noisy

**Caveat**: Interpretation depends on how abnormal labels were created. Validate against known failure modes in your fab.

---
## 3. Cluster Hypotheses — Investigation Priorities

Abnormal runs were grouped into clusters by signal pattern. Each cluster suggests different investigation directions.

| Cluster | Runs | Pattern | Hypothesis (verify with fab data) | Confidence |
|---------|------|---------|-----------------------------------|------------|
| 0 | 432 | Drift-dominant anomaly | Consider investigating: Equipment wear, Recipe dri… | moderate |
| 1 | 60 | Spike-dominant anomaly | Consider investigating: Contamination, Plasma inst… | higher |
| 2 | 39 | Spike-dominant anomaly | Consider investigating: Contamination, Plasma inst… | higher |
| 3 | 134 | Far from healthy but flat | Consider investigating: Process shift, Baseline dr… | higher |

### Suggested Investigations by Cluster

**Cluster 0** (432 runs):
- Consider investigating: Equipment wear, Recipe drift, Chamber conditioning
  - Schedule preventive maintenance
  - Verify recipe parameters
  - *Verify with maintenance logs, recipe data, and tool context before acting.*

**Cluster 1** (60 runs):
- Consider investigating: Contamination, Plasma instability, Sensor fault
  - Check chamber clean status
  - Review plasma recipe
  - *Verify with maintenance logs, recipe data, and tool context before acting.*

**Cluster 2** (39 runs):
- Consider investigating: Contamination, Plasma instability, Sensor fault
  - Check chamber clean status
  - Review plasma recipe
  - *Verify with maintenance logs, recipe data, and tool context before acting.*

**Cluster 3** (134 runs):
- Consider investigating: Process shift, Baseline drift, Different recipe variant
  - Compare to recent baseline
  - Check recipe version
  - *Verify with maintenance logs, recipe data, and tool context before acting.*


---
## 4. What You Can Safely Say vs What Requires Validation

| Message | Safe? |
|---------|-------|
| Abnormals are more common when spikes and drift are low | ✓ Yes — data supports this |
| This may indicate stuck or flat signals | ✓ Yes — as a hypothesis |
| Cluster X is spike-dominant; consider checking chamber/plasma/sensor | ✓ Yes — as investigation suggestion |
| Root cause is equipment wear | ✗ No — use 'hypothesis to investigate' |
| Schedule maintenance based on this analysis alone | ✗ No — validate with domain data first |


---
## 5. Recommended Workflow for Using This Analysis

1. **Prioritize**: Use cluster and scenario info to decide which runs to review first.
2. **Hypothesize**: Use the suggested investigations as a starting checklist.
3. **Validate**: Cross-check with tool logs, recipe data, maintenance records.
4. **Act**: Only after domain validation, proceed with maintenance or process changes.
