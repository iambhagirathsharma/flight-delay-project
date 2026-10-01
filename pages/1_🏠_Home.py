"""
Page 1: Home & Project Overview (CamPool Light Edition)
------------------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import (
    apply_custom_css, load_clean_data, load_data_source, render_kpi_card
)

def render_home():
    apply_custom_css()

    # CamPool-inspired Hero Banner
    st.markdown("""
    <div style="background: linear-gradient(135deg, #E4F0D3 0%, #FAFBF7 100%); border: 1px solid #D2E4B8; border-radius: 20px; padding: 36px 40px; margin-bottom: 24px;">
        <div style="font-size: 0.82rem; font-weight: 800; color: #0F382C; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px;">
            • Flight Intelligence for Indian Aviation
        </div>
        <div style="font-size: 2.6rem; font-weight: 900; color: #0F382C; line-height: 1.15; letter-spacing: -0.03em; margin-bottom: 14px;">
            Your flights.<br>Your schedule.<br>Delays predicted.
        </div>
        <div style="font-size: 1.05rem; color: #3A554A; max-width: 650px; line-height: 1.5; margin-bottom: 20px; font-weight: 500;">
            A human-centered data science & machine learning dashboard built to analyze domestic air travel patterns and forecast departure delays across Indian airports.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Data Source Banner
    data_source = load_data_source()
    if "INDIA" in data_source:
        st.markdown('<div class="badge-real">🟢 DATA SOURCE: Realistic Indian Domestic Flight Dataset (200,000 Records)</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="badge-real">🟢 DATA SOURCE: {data_source}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4 Key KPI Cards
    df = load_clean_data()
    st.markdown("### 📈 Domestic Aviation Overview")

    if not df.empty:
        total_flights = len(df)
        delayed_flights = int(df['delayed'].sum())
        delay_rate = (delayed_flights / total_flights) * 100
        avg_delay = df['ARRIVAL_DELAY'].mean()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_kpi_card("Total Domestic Flights", f"{total_flights:,}", "Analyzed Sample Records", "✈️")
        with col2:
            render_kpi_card("Delayed Flights", f"{delayed_flights:,}", "Arrival Delay > 15m", "⚠️")
        with col3:
            render_kpi_card("Domestic Delay Rate", f"{delay_rate:.2f}%", "Indian Industry Average", "📊")
        with col4:
            render_kpi_card("Average Arrival Delay", f"{avg_delay:.1f} mins", "Across All Sample Routes", "⏱️")
    else:
        st.warning("Cleaned dataset not found. Please run data_prep.py.")

    st.markdown("---")

    # Pipeline Flow Cards (CamPool Card Style)
    st.markdown("### 🔄 End-to-End Pipeline Flow")
    flow_col1, flow_col2, flow_col3, flow_col4, flow_col5 = st.columns(5)
    with flow_col1:
        st.markdown('<div class="flow-card">📥 1. Indian Data<br><small style="color:#526B60; font-weight:500;">200k Flights</small></div>', unsafe_allow_html=True)
    with flow_col2:
        st.markdown('<div class="flow-card">🧹 2. Cleaning & Prep<br><small style="color:#526B60; font-weight:500;">Leakage Safeguards</small></div>', unsafe_allow_html=True)
    with flow_col3:
        st.markdown('<div class="flow-card">📊 3. Interactive EDA<br><small style="color:#526B60; font-weight:500;">India Map & Heatmaps</small></div>', unsafe_allow_html=True)
    with flow_col4:
        st.markdown('<div class="flow-card">🤖 4. Model Training<br><small style="color:#526B60; font-weight:500;">3 ML Classifiers</small></div>', unsafe_allow_html=True)
    with flow_col5:
        st.markdown('<div class="flow-card">🖥️ 5. Web Dashboard<br><small style="color:#526B60; font-weight:500;">Streamlit + Plotly</small></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Key Insights Section
    st.markdown("### 💡 Key Findings & Operational Insights")

    insight_col1, insight_col2 = st.columns(2)

    with insight_col1:
        st.info("🌫️ **1. North India Winter Fog Disruptions (Dec–Jan):** Airports like Delhi (DEL), Lucknow (LKO), Amritsar (ATQ), and Chandigarh (IXC) experience severe morning delays (>30% delay rate) due to heavy dense fog.")
        st.info("🌧️ **2. Southwest Monsoon Spikes (July–August):** Mumbai (BOM), Kochi (COK), and Goa (GOI) register significant delay spikes during peak monsoon downpours.")
        st.info("🏢 **3. Metro Hub Bottlenecks (DEL, BOM, BLR):** Delhi (DEL), Mumbai (BOM), and Bengaluru (BLR) handle ~54% of domestic traffic and exhibit higher delay rates during evening rush hours (17:00–21:00).")

    with insight_col2:
        st.info("✈️ **4. Carrier Punctuality Patterns:** IndiGo (6E) and Vistara (UK) maintain superior OTP (On-Time Performance) compared to other regional carriers.")
        st.info("🎯 **5. High Predictive Accuracy:** Gradient Boosting achieves **79.0% Accuracy** and **0.769 ROC-AUC** for Indian domestic flights using pre-departure features.")

if __name__ == "__main__":
    render_home()
