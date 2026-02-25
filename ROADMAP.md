# Semiconductor Equipment Health — Project Roadmap

> **Core Purpose:** Build a root-cause-driven system that (1) discovers *why* abnormal runs occur, (2) proposes mitigation strategies, and (3) empowers engineers via GenAI/RAG for troubleshooting.

---

## Executive Summary

| Phase | Focus | Outcome |
|-------|--------|---------|
| **1** | Data Discovery & Root Cause Analysis | Taxonomy of abnormal types + root causes |
| **2** | Insight Dashboards | Multiple dashboards for scenario-based exploration |
| **3** | Mitigation Strategies | Actionable strategies per root cause |
| **4** | RAG / GenAI Layer | Engineer-facing Q&A and troubleshooting assistant |

---

# Phase 1: Data Discovery & Root Cause Analysis

## 1.1 Objective

Understand the **different kinds of abnormal runs** and the **underlying reasons** behind them. This is the foundation for everything else.

## 1.2 Feature Engineering (Time-Series → Interpretable Features)

The raw data is 152 time steps per run. Derive features that capture *how* a run behaves:

| Feature Category | Examples | Why It Matters |
|------------------|----------|----------------|
| **Shape** | Rise/fall slope, peak position, plateau duration | Different process phases behave differently when abnormal |
| **Spikes** | Max value, spike count, spike location (early/mid/late) | Spikes often indicate sensor drift, plasma instability, or contamination |
| **Drift** | Linear trend, mean shift between first/last half | Gradual drift suggests equipment wear or recipe drift |
| **Variance** | Std dev, range, IQR | High variance = instability; low variance = stuck sensor |
| **Phase-based** | Mean/std in t1–50, t51–100, t101–152 | Process has phases (e.g., ramp, hold, cool); anomalies may be phase-specific |
| **Pattern similarity** | DTW distance to healthy centroid, correlation to baseline | How "far" is this run from normal? |
| **Statistical** | Skewness, kurtosis | Asymmetry and tail behavior reveal outlier patterns |

**Deliverable:** `features/` module with functions to compute these from raw signals.

## 1.3 Abnormal Run Segmentation (Clustering)

**Goal:** Group abnormal runs into **distinct types** (e.g., "spike-dominant", "drift-dominant", "phase-2 anomaly").

**Approach:**
1. Use only abnormal runs (label = -1).
2. Cluster on engineered features (e.g., K-Means, HDBSCAN, or GMM).
3. Validate clusters: do they have distinct signal shapes? Different phase behavior?
4. Name clusters with domain meaning (e.g., "Early Spike", "Late Drift", "High Variance").

**Deliverable:** Cluster labels for each abnormal run + cluster profiles (mean signal, feature distributions).

## 1.4 Scenario Discovery

**Goal:** Find **scenarios** where abnormal runs are over-represented vs normal.

**Scenarios** = combinations of conditions that define a "context". With current data (no explicit metadata), scenarios must be **derived**:

| Scenario Type | How to Derive | Example |
|---------------|---------------|---------|
| **Signal-region** | Which time windows (e.g., t0–30, t31–80) have highest deviation? | "Abnormals concentrated in ramp phase" |
| **Feature-space** | Bins of key features (e.g., high drift + low variance) | "High-drift, low-variance runs are 3× more likely abnormal" |
| **Cluster × phase** | Cross-tabulate cluster vs phase of max deviation | "Cluster 2 anomalies occur mostly in phase 3" |
| **Run sequence** | If run order is known: consecutive abnormals? | "Abnormals tend to cluster in time (batch effect)" |

**Deliverable:** Scenario definitions + enrichment of each run with scenario tags.

## 1.5 Root Cause Hypotheses

**Goal:** Translate patterns into **actionable root cause hypotheses**.

| Root Cause Type | How to Infer | Example |
|-----------------|--------------|---------|
| **Equipment wear** | Gradual drift over run index; similar pattern across runs | "Increasing baseline drift suggests chamber conditioning needed" |
| **Recipe/process** | Phase-specific anomalies; certain clusters tied to specific phases | "Phase 2 instability → check recipe step 2 parameters" |
| **Sensor fault** | Stuck/flat signal, impossible spikes | "Sensor at t45–60 shows stuck behavior" |
| **Contamination** | Sudden spikes, variance increase in specific region | "Spike cluster correlates with post-clean runs" |
| **Environmental** | Batch/time-of-day effects if metadata exists | "Higher abnormal rate in certain shifts" |

**Deliverable:** Root cause taxonomy + mapping: cluster → likely root cause(s).

## 1.6 Data Discovery Workflow (Notebooks)

| Notebook | Purpose |
|----------|---------|
| `02_feature_engineering.ipynb` | Compute all derived features; validate against domain intuition |
| `03_abnormal_clustering.ipynb` | Cluster abnormals; profile each cluster |
| `04_scenario_discovery.ipynb` | Define scenarios; compute abnormal vs normal rates per scenario |
| `05_root_cause_analysis.ipynb` | Link clusters/scenarios to root cause hypotheses; document findings |

**Output Artifacts:**
- `data/processed/run_features.csv` — features per run
- `data/processed/abnormal_clusters.csv` — cluster assignments
- `data/processed/scenario_definitions.json` — scenario logic
- `data/processed/root_cause_taxonomy.json` — cluster → root cause mapping

---

# Phase 2: Insight Dashboards

## 2.1 Dashboard Architecture

Multiple dashboards, each answering a different question. Built with **Streamlit** or **Gradio** (or Dash/Plotly).

## 2.2 Dashboard 1: Abnormal Run Explorer

**Purpose:** Browse and compare abnormal runs by type.

| Component | Description |
|-----------|-------------|
| Cluster filter | Select one or more abnormal clusters |
| Run selector | Pick a run; show its signal vs healthy baseline |
| Cluster profile | Mean signal ± std for selected cluster(s) |
| Feature distribution | Histogram of key features for selected cluster vs normal |

## 2.3 Dashboard 2: Scenario Analysis

**Purpose:** "In scenario X, abnormals are N× more common than normal."

| Component | Description |
|-----------|-------------|
| Scenario selector | Dropdown of discovered scenarios |
| Rate comparison | Bar chart: abnormal % vs normal % in scenario |
| Scenario definition | Text: what defines this scenario (e.g., "Phase 2 variance > 0.5") |
| Drill-down | List of runs in scenario; link to Explorer |

## 2.4 Dashboard 3: Root Cause Overview

**Purpose:** High-level view of root cause distribution and trends.

| Component | Description |
|-----------|-------------|
| Root cause pie/bar | Count of runs per root cause (or cluster proxy) |
| Time trend | If run order exists: root cause over time |
| Cross-tab | Root cause × scenario heatmap |
| Top recommendations | "Most common: Equipment wear (42%); consider preventive maintenance" |

## 2.5 Dashboard 4: Comparative Analysis

**Purpose:** Compare a selected abnormal run to similar normal runs.

| Component | Description |
|-----------|-------------|
| Run picker | Select abnormal run |
| Similar normals | K-NN in feature space; show top 5 most similar normal runs |
| Difference highlight | Where does the abnormal deviate most? (residual plot, SHAP-like) |
| "What-if" | "If this run had normal phase-2 behavior, would it be classified normal?" |

## 2.6 Technical Stack for Dashboards

- **Streamlit** (recommended): Fast to build, good for internal tools
- **Gradio**: If you want to keep consistency with existing app
- **Plotly**: Interactive charts
- **Persistence**: Load from `data/processed/` artifacts

---

# Phase 3: Mitigation Strategies

## 3.1 Strategy Framework

For each **root cause**, define a **strategy** with:

| Field | Description |
|-------|-------------|
| Root cause | Link to taxonomy |
| Strategy name | Short, actionable title |
| Actions | Concrete steps (e.g., "Run chamber clean", "Check sensor calibration") |
| Trigger | When to apply (e.g., "If cluster = Spike-Dominant and scenario = Phase 2") |
| Priority | Critical / High / Medium / Low |
| Evidence | Link to analysis that supports this (e.g., "Based on 127 runs in cluster 2") |

## 3.2 Example Strategies (Template)

| Root Cause | Strategy | Actions |
|------------|----------|---------|
| Equipment wear | Preventive maintenance | Schedule chamber clean every N runs; monitor drift trend |
| Phase-specific instability | Recipe tuning | Review recipe step for phase 2; tighten tolerance |
| Sensor fault | Calibration check | Flag runs with stuck/flat sensor; escalate to metrology |
| Contamination | Post-clean validation | Add validation run after clean; extend conditioning if needed |

## 3.3 Strategy Recommendation Engine

**Input:** Run features + cluster + scenario  
**Output:** Ranked list of applicable strategies with confidence

**Logic:**
1. Map run → cluster → root cause(s)
2. Filter strategies by root cause
3. Optionally re-rank by scenario match or historical effectiveness (if data exists)

## 3.4 Deliverables

- `strategies/root_cause_strategies.json` — structured strategy definitions
- `strategies/recommendation_engine.py` — function to recommend strategies for a run
- Integration into Dashboards 1 & 3 (e.g., "Recommended actions" panel)

---

# Phase 4: RAG / GenAI Layer

## 4.1 Purpose

Engineers can ask questions in natural language and get answers grounded in:
- Root cause analysis
- Scenario insights
- Mitigation strategies
- Raw statistics and patterns

## 4.2 Knowledge Base (What to Index)

| Document Type | Source | Use Case |
|---------------|--------|----------|
| Root cause taxonomy | `root_cause_taxonomy.json` + narrative | "What causes spike-type abnormals?" |
| Cluster profiles | Mean signals, feature stats, descriptions | "What does cluster 2 look like?" |
| Scenario definitions | `scenario_definitions.json` | "When are abnormals more common?" |
| Mitigation strategies | `root_cause_strategies.json` | "What should I do for drift-type issues?" |
| Analysis summaries | Markdown reports from notebooks | "What did we find about phase 2?" |
| Key statistics | Pre-computed (e.g., "665 abnormal, 10.8% rate") | "How many abnormal runs do we have?" |

## 4.3 RAG Architecture

```
User Query → Embedding → Vector DB (similarity search) → Retrieved chunks
                                                    ↓
User Query + Retrieved chunks → LLM (with system prompt) → Answer
```

**Components:**
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` or similar
- **Vector store:** ChromaDB, FAISS, or LanceDB (local, no API key)
- **LLM:** OpenAI API, Anthropic, or local (Ollama/Llama)
- **Chunking:** Semantic chunks (by section) + overlap for context

## 4.4 Document Preparation

1. **Convert artifacts to text:**
   - JSON → formatted markdown (e.g., "Root cause: Equipment wear. Clusters: 1, 3. Description: ...")
   - Cluster profiles → "Cluster 2: Early spike pattern. Mean signal rises at t20. 127 runs."
2. **Add metadata:** source file, type (strategy, taxonomy, etc.)
3. **Chunk:** ~500 tokens per chunk with overlap
4. **Embed & store**

## 4.5 System Prompt for RAG

```
You are an expert semiconductor equipment engineer assistant. You have access to 
analysis data from wafer processing runs, including:
- Root cause taxonomy for abnormal runs
- Cluster profiles and signal patterns
- Scenario definitions and abnormal rates
- Mitigation strategies per root cause

Answer questions based ONLY on the retrieved context. If the context doesn't 
contain relevant information, say so. Be concise and actionable. Use 
engineering terminology appropriately.
```

## 4.6 Integration

- **Option A:** Standalone Streamlit/Gradio app with chat interface
- **Option B:** Add "Ask the Assistant" tab to existing dashboards
- **Option C:** API endpoint for integration with other tools (Slack, Teams)

## 4.7 Deliverables

- `rag/` directory: document loader, chunker, embedding, vector store
- `rag/build_index.py` — script to rebuild index from artifacts
- `rag/query.py` — query function
- Chat UI (Streamlit or Gradio)

---

# Implementation Order

```
Week 1–2:  Phase 1.2–1.3  (Feature engineering + clustering)
Week 2–3:  Phase 1.4–1.6  (Scenario discovery + root cause + notebooks)
Week 3–4:  Phase 2       (Dashboards 1 & 2 first)
Week 4–5:  Phase 2       (Dashboards 3 & 4)
Week 5–6:  Phase 3       (Strategies + recommendation engine)
Week 6–7:  Phase 4       (RAG: index build + chat UI)
Week 7+:   Integration, polish, documentation
```

---

# Folder Structure (Proposed)

```
semiconductor-equipment-health-1/
├── README.md
├── ROADMAP.md                 # This file
├── requirements.txt
├── app.py                     # Existing Gradio demo (keep)
├── data/
│   ├── raw/
│   │   ├── Wafer_TRAIN.txt
│   │   └── Wafer_TEST.txt
│   └── processed/
│       ├── run_features.csv
│       ├── abnormal_clusters.csv
│       ├── scenario_definitions.json
│       └── root_cause_taxonomy.json
├── features/
│   ├── __init__.py
│   ├── shape.py
│   ├── spikes.py
│   ├── drift.py
│   └── ...
├── strategies/
│   ├── root_cause_strategies.json
│   └── recommendation_engine.py
├── notebooks/
│   ├── 01_data_overview.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_abnormal_clustering.ipynb
│   ├── 04_scenario_discovery.ipynb
│   └── 05_root_cause_analysis.ipynb
├── dashboards/
│   ├── 1_abnormal_explorer.py
│   ├── 2_scenario_analysis.py
│   ├── 3_root_cause_overview.py
│   └── 4_comparative_analysis.py
└── rag/
    ├── build_index.py
    ├── query.py
    ├── documents/             # Generated markdown from artifacts
    └── vector_store/          # Chroma/FAISS persistence
```

---

# Success Criteria

| Phase | Metric |
|-------|--------|
| 1 | ≥3 distinct abnormal clusters with interpretable profiles; ≥2 scenarios with significant abnormal enrichment |
| 2 | 4 dashboards operational; engineers can explore any abnormal run and scenario |
| 3 | ≥1 strategy per root cause; recommendation engine returns relevant strategies |
| 4 | RAG answers questions with citations; engineers report usefulness in troubleshooting |

---

# Dependencies to Add

```
scikit-learn
scipy
hdbscan          # For density-based clustering
streamlit        # Dashboards
plotly
chromadb         # Vector store for RAG
sentence-transformers  # Embeddings
openai           # Or anthropic, ollama
```

---

*Last updated: Feb 2025*
