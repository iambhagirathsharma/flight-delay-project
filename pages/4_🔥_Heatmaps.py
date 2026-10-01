"""
Page 4: Multidimensional Delay Heatmaps (Indian Domestic Aviation)
---------------------------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import (
    apply_custom_css, load_clean_data, build_hour_dow_heatmap, build_airline_month_heatmap
)

def render_heatmaps():
    apply_custom_css()

    st.title("🔥 Multidimensional Delay Heatmaps")
    st.markdown("Visualize delay rates across combined temporal and operational dimensions in the Indian domestic flight network.")

    df_flights = load_clean_data()
    if df_flights.empty:
        st.warning("Clean dataset missing.")
        return

    tab_h1, tab_h2 = st.tabs(["⏰ Hour x Day of Week", "✈️ Carrier x Month"])

    with tab_h1:
        st.subheader("Departure Hour vs Day of Week Delay Matrix")
        with st.spinner("Building Hour x Day of Week Heatmap..."):
            fig1 = build_hour_dow_heatmap(df_flights)
            st.plotly_chart(fig1, use_container_width=True)

        with st.expander("💡 **Key Heatmap Insights (Indian Network)**"):
            st.markdown("""
            - **Evening Surge:** Delay probabilities rise after 16:00 and peak between 18:00 and 21:00 due to turnaround accumulation at major Metro hubs (DEL, BOM, BLR).
            - **Friday/Sunday Peak:** Friday and Sunday evenings show elevated delay densities owing to weekend domestic travel.
            - **Early Morning Flights:** Flights scheduled between 05:00 and 08:00 exhibit significantly lower operational delays (<8%).
            """)

    with tab_h2:
        st.subheader("Indian Carrier vs Month Delay Matrix")
        with st.spinner("Building Carrier x Month Heatmap..."):
            fig2 = build_airline_month_heatmap(df_flights)
            st.plotly_chart(fig2, use_container_width=True)

        with st.expander("💡 **Key Heatmap Insights (Monsoon & Winter Fog)**"):
            st.markdown("""
            - **Winter Fog (Dec–Jan):** North Indian winter fog causes month-wide delay surges for carriers operating high Delhi/Lucknow/Amritsar schedules.
            - **Monsoon Downpours (July–Aug):** Heavy rainfall in Western & Southern coastal hubs (Mumbai BOM, Kochi COK, Goa GOI) triggers seasonal delay spikes.
            - **Carrier OTP Comparison:** IndiGo (6E) and Vistara (UK) maintain consistently higher On-Time Performance (lower heat intensity) across all months compared to regional carriers.
            """)

if __name__ == "__main__":
    render_heatmaps()
