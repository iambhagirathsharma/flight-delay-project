"""
Page 3: Indian Domestic Route Delay Explorer
-------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import apply_custom_css, load_clean_data, render_kpi_card, build_route_hour_chart

def render_route_explorer():
    apply_custom_css()

    st.title("🛫 Indian Route Delay Explorer")
    st.markdown("Analyze delay probabilities and optimal departure hours for specific Indian flight routes (e.g. DEL-BOM, BLR-DEL, BOM-MAA).")

    df_flights = load_clean_data()
    if df_flights.empty:
        st.warning("Flight dataset is empty.")
        return

    # Select Origin & Carrier/Filter
    col1, col2 = st.columns(2)
    with col1:
        origin_airports = sorted(df_flights['origin_airport'].unique().tolist())
        selected_origin = st.selectbox("Select Origin Indian Airport:", options=origin_airports, index=0)

    with col2:
        available_carriers = sorted(df_flights[df_flights['origin_airport'] == selected_origin]['airline_name'].unique().tolist())
        if available_carriers:
            selected_carrier = st.selectbox("Select Carrier / Airline (Optional):", options=["All Carriers"] + available_carriers)
        else:
            selected_carrier = "All Carriers"

    # Filter route DataFrame
    route_df = df_flights[df_flights['origin_airport'] == selected_origin].copy()
    if selected_carrier != "All Carriers":
        route_df = route_df[route_df['airline_name'] == selected_carrier]

    if route_df.empty:
        st.warning(f"No flights found for Origin {selected_origin} with carrier {selected_carrier}.")
        return

    st.markdown("---")

    # Route Statistics
    total_flights = len(route_df)
    delayed_flights = int(route_df['delayed'].sum())
    delay_rate = (delayed_flights / total_flights) * 100
    avg_delay = route_df['ARRIVAL_DELAY'].mean()

    # Find best and worst hour
    hour_stats = route_df.groupby('hour')['delayed'].agg(['mean', 'count']).reset_index()
    valid_hours = hour_stats[hour_stats['count'] >= 5]
    if not valid_hours.empty:
        best_hour_row = valid_hours.sort_values(by='mean').iloc[0]
        worst_hour_row = valid_hours.sort_values(by='mean', ascending=False).iloc[0]
        best_hour_str = f"{int(best_hour_row['hour']):02d}:00 ({best_hour_row['mean']*100:.1f}% delay)"
        worst_hour_str = f"{int(worst_hour_row['hour']):02d}:00 ({worst_hour_row['mean']*100:.1f}% delay)"
    else:
        best_hour_str = "N/A"
        worst_hour_str = "N/A"

    # Route KPI Cards
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        render_kpi_card("Route Flights", f"{total_flights:,}", f"From {selected_origin}", "🛫")
    with kpi_col2:
        render_kpi_card("Route Delay Rate", f"{delay_rate:.2f}%", f"{delayed_flights:,} Delayed Flights", "⚠️")
    with kpi_col3:
        render_kpi_card("Best Departure Hour", best_hour_str, "Lowest Delay Risk", "🟢")
    with kpi_col4:
        render_kpi_card("Worst Departure Hour", worst_hour_str, "Highest Delay Risk", "🔴")

    st.markdown("<br>", unsafe_allow_html=True)

    # Plotly Hourly Chart for Route
    with st.spinner("Generating route hourly delay distribution..."):
        fig = build_route_hour_chart(route_df)
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    render_route_explorer()
