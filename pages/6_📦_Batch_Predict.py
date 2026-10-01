"""
Page 6: Batch CSV Flight Delay Predictor (Indian Aviation)
---------------------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import apply_custom_css, load_saved_model, load_clean_data

def render_batch_predict():
    apply_custom_css()

    st.title("📦 Batch CSV Flight Delay Predictor")
    st.markdown("Upload a CSV file containing multiple Indian domestic flight itineraries to run high-speed batch predictions.")

    model = load_saved_model()
    if model is None:
        st.error("Saved Machine Learning model ('outputs/model.pkl') not loaded. Run train.py first.")
        return

    # Sample Template Generator with Indian data
    df_clean = load_clean_data()
    if not df_clean.empty:
        sample_df = df_clean[['hour', 'day_of_week', 'month', 'distance', 'airline', 'origin_airport']].head(10)
    else:
        sample_df = pd.DataFrame([
            {'hour': 18, 'day_of_week': 5, 'month': 12, 'distance': 1150.0, 'airline': '6E', 'origin_airport': 'DEL'},
            {'hour': 8, 'day_of_week': 2, 'month': 3, 'distance': 850.0, 'airline': 'AI', 'origin_airport': 'BOM'},
            {'hour': 20, 'day_of_week': 7, 'month': 7, 'distance': 1400.0, 'airline': 'UK', 'origin_airport': 'BLR'}
        ])

    st.markdown("#### 📄 Template File Download")
    col_t1, col_t2 = st.columns([2, 1])
    with col_t1:
        st.markdown("Download this 10-row sample Indian domestic flight CSV template to test batch prediction:")
    with col_t2:
        sample_csv = sample_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Sample Indian CSV Template",
            data=sample_csv,
            file_name="sample_indian_flights_batch.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("---")

    # File Uploader
    st.markdown("#### 📤 Upload Flight CSV File")
    uploaded_file = st.file_uploader("Choose a CSV file:", type=['csv'])

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded {len(df_upload):,} rows from file!")

            required_cols = ['hour', 'day_of_week', 'month', 'distance', 'airline', 'origin_airport']
            missing_cols = [c for c in required_cols if c not in df_upload.columns]

            if missing_cols:
                st.error(f"Missing required columns in uploaded CSV: `{missing_cols}`. Required columns are: `{required_cols}`.")
                return

            with st.spinner(f"Running ML pipeline inference on {len(df_upload):,} flights..."):
                X_batch = df_upload[required_cols].copy()
                probs = model.predict_proba(X_batch)[:, 1] * 100
                preds = model.predict(X_batch)

                df_result = df_upload.copy()
                df_result['delay_probability_%'] = probs.round(2)
                df_result['delay_predicted'] = preds
                df_result['status_label'] = df_result['delay_predicted'].map({1: 'Delayed (>15m)', 0: 'On-Time'})

            # Summary Metrics
            b_total = len(df_result)
            b_delayed = (preds == 1).sum()
            b_rate = (b_delayed / b_total) * 100

            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Batch Total Flights", f"{b_total:,}")
            m_col2.metric("Predicted Delayed Flights", f"{b_delayed:,}")
            m_col3.metric("Predicted Delay Rate", f"{b_rate:.2f}%")

            st.markdown("#### 📊 Prediction Results Preview")
            st.dataframe(df_result, use_container_width=True)

            # Download Predictions CSV
            result_csv = df_result.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Complete Predictions CSV",
                data=result_csv,
                file_name="indian_flight_delay_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Error parsing or processing CSV file: {e}")

if __name__ == "__main__":
    render_batch_predict()
