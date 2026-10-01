"""
Page 8: Interactive Data Explorer
--------------------------------
"""

import streamlit as st
import pandas as pd
from utils import apply_custom_css, load_clean_data

def render_data_explorer():
    apply_custom_css()

    st.title("📁 Interactive Dataset Explorer")
    st.markdown("Filter, search, inspect, and export preprocessed flight data.")

    df = load_clean_data()
    if df.empty:
        st.warning("Clean flight dataset is empty. Run data_prep.py first.")
        return

    # Sidebar / Expander Filters
    with st.expander("🔍 **Dataset Filter Controls**", expanded=True):
        col_f1, col_f2, col_f3, col_f4 = st.columns(4)

        with col_f1:
            all_airlines = sorted(df['airline_name'].dropna().unique().tolist())
            sel_airlines = st.multiselect("Filter Airlines:", options=all_airlines, default=[])

        with col_f2:
            all_months = sorted(df['month'].unique().tolist())
            sel_months = st.multiselect("Filter Months:", options=all_months, default=[])

        with col_f3:
            all_airports = sorted(df['origin_airport'].unique().tolist())
            sel_airports = st.multiselect("Filter Origins:", options=all_airports, default=[])

        with col_f4:
            delay_status_opt = st.radio("Delay Status:", options=["All", "Delayed (>15m)", "On-Time"])

    # Apply Filtering
    filtered_df = df.copy()
    if sel_airlines:
        filtered_df = filtered_df[filtered_df['airline_name'].isin(sel_airlines)]
    if sel_months:
        filtered_df = filtered_df[filtered_df['month'].isin(sel_months)]
    if sel_airports:
        filtered_df = filtered_df[filtered_df['origin_airport'].isin(sel_airports)]

    if delay_status_opt == "Delayed (>15m)":
        filtered_df = filtered_df[filtered_df['delayed'] == 1]
    elif delay_status_opt == "On-Time":
        filtered_df = filtered_df[filtered_df['delayed'] == 0]

    st.markdown(f"Showing **{len(filtered_df):,}** matching rows (out of {len(df):,} total clean records).")

    # Dataframe Display
    st.dataframe(filtered_df, use_container_width=True)

    # Download Filtered Data
    st.markdown("#### 📥 Export Filtered Data")
    csv_bytes = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv_bytes,
        file_name="filtered_clean_flights.csv",
        mime="text/csv",
        use_container_width=True
    )

if __name__ == "__main__":
    render_data_explorer()
