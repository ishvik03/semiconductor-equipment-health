#!/usr/bin/env python3
"""
Equipment Health Analysis Dashboards

Scenario Analysis | Root Cause Overview | Abnormal Run Explorer

Usage: streamlit run dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"


def load_scenario_data():
    path = PROCESSED_DIR / "scenario_definitions.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_analysis_summary():
    path = PROCESSED_DIR / "analysis_summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_dashboard_data():
    """Load or build features + clusters + raw signals for Explorer."""
    from features.data_loader import load_wafer_data, validate_wafer_data
    from features.pipeline import build_feature_dataframe
    from features.clustering import cluster_abnormal_runs

    X_train, y_train, X_test, y_test = load_wafer_data()
    validate_wafer_data(X_train, y_train, X_test, y_test)
    df_train, df_test = build_feature_dataframe(X_train, y_train, X_test)
    labels_train, labels_test, _ = cluster_abnormal_runs(
        df_train, df_test, y_train, y_test
    )

    df_test = df_test.copy()
    df_test["label"] = y_test.values
    df_test["cluster"] = labels_test
    df_test["run_idx"] = range(len(df_test))

    # Healthy baseline
    healthy_baseline = X_train[y_train == 1].mean(axis=0).values

    return {
        "df": df_test,
        "X_test": X_test,
        "y_test": y_test,
        "healthy_baseline": healthy_baseline,
    }


# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Equipment Health Analysis",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 Equipment Health Analysis")
st.caption("Statistical patterns only. Hypotheses require domain validation.")

tab1, tab2, tab3 = st.tabs(["Scenario Analysis", "Root Cause Overview", "Abnormal Run Explorer"])

# -----------------------------------------------------------------------------
# Tab 1: Scenario Analysis
# -----------------------------------------------------------------------------
with tab1:
    scenario_data = load_scenario_data()
    if scenario_data:
        baseline = scenario_data.get("baseline_abnormal_rate", 0)
        st.metric("Overall abnormal rate (baseline)", f"{baseline:.1%}")

        st.info("**What we look for:** Scenarios where the abnormal rate is *higher* than the overall baseline. That helps narrow down which conditions to investigate.")

        over = scenario_data.get("over_represented", [])
        if over:
            st.subheader("Scenarios with higher abnormal rate")
            for r in over:
                # Human-readable scenario name
                name = r["scenario"].replace("_", " ").title()
                st.markdown(f"### {name}")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Abnormal rate", f"{r['abnormal_rate']:.1%}", f"{r['n_abnormal']} / {r['n_runs']} runs")
                with col2:
                    st.metric("Enrichment", f"{r['enrichment']}×", "vs baseline")
                st.caption(f"**What this means:** In runs with *{name.lower()}*, abnormals are **{r['enrichment']}× more likely** than overall (baseline {r['baseline_rate']:.1%}).")
                st.divider()

        # All rates as optional expander
        all_rates = scenario_data.get("all_rates", [])
        if all_rates:
            with st.expander("View all scenario rates"):
                df_rates = pd.DataFrame(all_rates)
                df_rates["abnormal_rate"] = df_rates["abnormal_rate"].apply(lambda x: f"{x:.1%}")
                df_rates["enrichment"] = df_rates["enrichment"].apply(lambda x: f"{x:.2f}×")
                st.dataframe(df_rates[["scenario", "n_runs", "n_abnormal", "abnormal_rate", "enrichment"]], use_container_width=True)
    else:
        st.warning("Run `python run_scenario_discovery.py` first.")

# -----------------------------------------------------------------------------
# Tab 2: Root Cause Overview
# -----------------------------------------------------------------------------
with tab2:
    summary = load_analysis_summary()
    if summary:
        clusters = summary.get("cluster_hypotheses", [])
        st.subheader("Cluster distribution")
        if clusters:
            import plotly.express as px
            df_cl = pd.DataFrame([
                {"Cluster": c["cluster"], "Runs": c["n_runs"]}
                for c in clusters
            ])
            fig = px.bar(df_cl, x="Cluster", y="Runs", title="Abnormal runs per cluster")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Hypotheses by cluster")
        for c in clusters:
            with st.expander(f"Cluster {c['cluster']} — {c['n_runs']} runs"):
                for h in c.get("hypotheses", []):
                    st.write(f"**Pattern:** {h['pattern']}")
                    st.write(f"**Hypothesis:** {h['hypothesis']}")
                    st.write(f"**Confidence:** {h['confidence']}")
                    st.write("**Suggested investigations:**")
                    for act in h["suggested_investigations"]:
                        st.write(f"- {act}")
                    st.caption(h["caveat"])
    else:
        st.warning("Run `python generate_manufacturer_report.py` first.")

# -----------------------------------------------------------------------------
# Tab 3: Abnormal Run Explorer
# -----------------------------------------------------------------------------
with tab3:
    try:
        data = load_dashboard_data()
        df = data["df"]
        X_test = data["X_test"]
        healthy_baseline = data["healthy_baseline"]

        abn_df = df[df["label"] == -1].copy()
        if abn_df.empty:
            st.warning("No abnormal runs in test set.")
        else:
            cluster_options = sorted(abn_df["cluster"].unique())
            selected_cluster = st.selectbox(
                "Filter by cluster",
                options=cluster_options,
                format_func=lambda x: f"Cluster {x} ({len(abn_df[abn_df['cluster']==x])} runs)",
            )
            filtered = abn_df[abn_df["cluster"] == selected_cluster]
            run_idx = st.selectbox(
                "Select run",
                options=filtered["run_idx"].tolist(),
                format_func=lambda i: f"Run {i}",
            )

            signal = X_test.iloc[run_idx].values
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=signal, name="Selected run", line=dict(color="blue")))
            fig.add_trace(go.Scatter(y=healthy_baseline, name="Healthy baseline", line=dict(dash="dash", color="green")))
            fig.update_layout(
                title="Signal vs Healthy Baseline",
                xaxis_title="Time step",
                yaxis_title="Value",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            row = df[df["run_idx"] == run_idx].iloc[0]
            st.write("**Run profile:**")
            st.write(f"- dist_to_healthy: {row['dist_to_healthy']:.2f}")
            st.write(f"- spike_count: {row['spike_count']:.0f}")
            st.write(f"- mean_shift: {row['mean_shift']:.4f}")
    except Exception as e:
        st.error(f"Could not load Explorer data: {e}")
        st.info("Ensure feature pipeline and clustering have been run.")
