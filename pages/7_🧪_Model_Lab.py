"""
Page 7: Model Evaluation Lab & Interactive Threshold Tuning
---------------------------------------------------------
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from utils import (
    apply_custom_css, load_metrics, load_test_eval_data,
    build_interactive_roc_plot, build_interactive_cm_plot
)

def render_model_lab():
    apply_custom_css()

    st.title("🧪 Model Evaluation & Decision Threshold Lab")
    st.markdown("Compare machine learning models (Logistic Regression, Random Forest, Gradient Boosting) and tune decision thresholds in real time.")

    df_metrics = load_metrics()
    test_eval_data = load_test_eval_data()

    if df_metrics.empty:
        st.warning("Metrics comparison table missing at 'outputs/metrics.csv'. Run train.py first.")
        return

    # 1. Macro Model Metrics Table
    st.subheader("📊 Comparative Classification Performance (Default Threshold = 0.50)")
    st.dataframe(df_metrics, use_container_width=True)

    st.markdown("---")

    # 2. Interactive ROC Curves & Confusion Matrix
    col_l1, col_l2 = st.columns(2)

    with col_l1:
        st.subheader("📈 Interactive ROC Curves")
        if test_eval_data:
            fig_roc = build_interactive_roc_plot(test_eval_data)
            st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.info("Test evaluation data missing.")

    with col_l2:
        st.subheader("🎯 Interactive Confusion Matrix")
        if test_eval_data:
            model_options = list(test_eval_data['probs_dict'].keys())
            selected_model_cm = st.selectbox("Select Model for Confusion Matrix:", options=model_options)

            probs = test_eval_data['probs_dict'][selected_model_cm]
            preds = (probs >= 0.50).astype(int)
            fig_cm = build_interactive_cm_plot(test_eval_data['y_test'], preds, selected_model_cm)
            st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("---")

    # 3. LIVE DECISION THRESHOLD LAB
    st.subheader("🎛️ Live Decision Threshold Simulator")
    st.markdown("""
    In imbalanced classification, adjusting the probability decision threshold from 0.50 allows balancing **Precision** (avoiding false alarms) vs **Recall** (catching maximum delays).
    """)

    if test_eval_data:
        probs_dict = test_eval_data['probs_dict']
        y_test = test_eval_data['y_test']

        lab_col1, lab_col2 = st.columns([1, 2])

        with lab_col1:
            selected_lab_model = st.selectbox("Select Model to Tune:", options=list(probs_dict.keys()), key="lab_model_select")
            custom_threshold = st.slider("Decision Probability Threshold:", min_value=0.05, max_value=0.95, value=0.50, step=0.01)

        with lab_col2:
            probs = probs_dict[selected_lab_model]
            custom_preds = (probs >= custom_threshold).astype(int)

            acc_t = accuracy_score(y_test, custom_preds)
            prec_t = precision_score(y_test, custom_preds, zero_division=0)
            rec_t = recall_score(y_test, custom_preds, zero_division=0)
            f1_t = f1_score(y_test, custom_preds, zero_division=0)

            st.markdown(f"#### Live Metrics @ Threshold = `{custom_threshold:.2f}` ({selected_lab_model})")
            t_col1, t_col2, t_col3, t_col4 = st.columns(4)
            t_col1.metric("Accuracy", f"{acc_t:.4f}")
            t_col2.metric("Precision", f"{prec_t:.4f}")
            t_col3.metric("Recall", f"{rec_t:.4f}")
            t_col4.metric("F1 Score", f"{f1_t:.4f}")

            # Plot live confusion matrix at custom threshold
            fig_custom_cm = build_interactive_cm_plot(y_test, custom_preds, f"{selected_lab_model} (Threshold = {custom_threshold:.2f})")
            st.plotly_chart(fig_custom_cm, use_container_width=True)

if __name__ == "__main__":
    render_model_lab()
