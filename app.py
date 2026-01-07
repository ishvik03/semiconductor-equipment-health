# ==================================================
# Semiconductor Equipment Health Monitor (Gradio)
# ==================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import gradio as gr

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# --------------------------------------------------
# Data loading (robust path handling)
# --------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "raw"

TRAIN_PATH = DATA_DIR / "Wafer_TRAIN.txt"
TEST_PATH  = DATA_DIR / "Wafer_TEST.txt"

train = pd.read_csv(TRAIN_PATH, header=None)
test  = pd.read_csv(TEST_PATH, header=None)

X_train = train.iloc[:, 1:]
y_train = train.iloc[:, 0]

X_test = test.iloc[:, 1:]
y_test = test.iloc[:, 0]


# --------------------------------------------------
# Model training (one-time)
# --------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Index of abnormal class (-1)
ABNORMAL_CLASS_INDEX = list(model.classes_).index(-1)

# Healthy baseline (average normal signal)
healthy_baseline = X_train[y_train == 1].mean(axis=0).values


# --------------------------------------------------
# Triage logic (business decision layer)
# --------------------------------------------------
def triage_decision(prob_abnormal):
    if prob_abnormal >= 0.7:
        return "CRITICAL STOP 🚨"
    elif prob_abnormal >= 0.5:
        return "WARNING — REVIEW ⚠️"
    else:
        return "NORMAL OPERATION ✅"


# --------------------------------------------------
# Core inspection function
# --------------------------------------------------
def inspect_wafer(sample_index):
    sample_index = int(sample_index)

    # Fetch historical wafer run
    signal = X_test.iloc[sample_index].values
    true_label = y_test.iloc[sample_index]

    # Scale & predict
    signal_scaled = scaler.transform(signal.reshape(1, -1))
    probs = model.predict_proba(signal_scaled)[0]
    prob_abnormal = probs[ABNORMAL_CLASS_INDEX]

    triage = triage_decision(prob_abnormal)

    # Plot signal vs healthy baseline
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(signal, label="Selected Wafer Run", alpha=0.85)
    ax.plot(
        healthy_baseline,
        linestyle="--",
        linewidth=2,
        label="Healthy Baseline (Avg Normal)",
        alpha=0.9
    )

    ax.set_ylim(-3, 3)
    ax.set_title("Wafer Sensor Signal vs Healthy Baseline")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Normalized Sensor Value")
    ax.legend()
    ax.grid(True)

    # Labels
    label_text = "NORMAL (1)" if true_label == 1 else "ABNORMAL (-1)"

    assessment = (
        f"Model-estimated abnormal risk: {prob_abnormal:.3f}\n"
        f"Triage decision: {triage}"
    )

    ground_truth = f"Actual outcome (for evaluation only): {label_text}"

    return fig, prob_abnormal, assessment, ground_truth


# --------------------------------------------------
# Gradio UI
# --------------------------------------------------
with gr.Blocks(title="Semiconductor Equipment Health Monitor") as demo:

    gr.Markdown(
        """
        ## 🏭 Semiconductor Equipment Health Monitor

        This interactive demo illustrates **early equipment health monitoring**
        using time-series sensor signals collected during wafer processing.

        **Business Goal**  
        Detect abnormal machine behavior *early* to prevent wafer scrap,
        reduce downtime, and protect yield.
        """
    )

    gr.Markdown(
        """
        ### 🔁 What happens when you move the slider?

        1. A **historical wafer run** is selected from the test dataset  
        2. The sensor signal is **normalized** using training statistics  
        3. A machine-learning model estimates **abnormal risk**  
        4. Risk is translated into an **engineering action**
        """
    )

    with gr.Row():
        sample_slider = gr.Slider(
            minimum=0,
            maximum=len(X_test) - 1,
            step=1,
            value=0,
            label="Select Historical Wafer Run",
            info="Each index represents one completed wafer processing run"
        )

    plot_output = gr.Plot(label="Sensor Signal Comparison")

    risk_meter = gr.Slider(
        minimum=0,
        maximum=1,
        value=0,
        step=0.01,
        interactive=False,
        label="Estimated Abnormal Risk"
    )

    assessment_box = gr.Textbox(
        label="Model Assessment",
        lines=3,
        interactive=False
    )

    with gr.Accordion("🔍 Ground Truth (Evaluation Only)", open=False):
        truth_box = gr.Textbox(
            label="Actual Label",
            interactive=False
        )

    sample_slider.change(
        fn=inspect_wafer,
        inputs=sample_slider,
        outputs=[plot_output, risk_meter, assessment_box, truth_box]
    )

    with gr.Accordion("🧠 Why this ML approach?", open=False):
        gr.Markdown(
            """
            - **Logistic Regression** provides calibrated probabilities, not just labels  
            - Probabilities enable **risk-based decisions**, not binary reactions  
            - Class-weighting improves detection of rare but costly failures  
            - Simple, auditable models are preferred in **safety-critical fabs**
            """
        )

    gr.Markdown(
        """
        ### 🧭 Interpretation Guide
        - ✅ **Normal** → Machine behaving as expected  
        - ⚠️ **Warning** → Review recommended  
        - 🚨 **Critical Stop** → High risk of equipment issue  

        This mirrors how **semiconductor service and process teams**
        monitor tool health in real production environments.
        """
    )


# --------------------------------------------------
# Launch app
# --------------------------------------------------
if __name__ == "__main__":
    demo.launch(share=True)
