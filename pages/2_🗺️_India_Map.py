"""
Page 2: Detailed Interactive Indian Airport Geographic Map
---------------------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import apply_custom_css, load_clean_data, load_airports, build_us_map_scatter

def render_india_map():
    apply_custom_css()

    st.title("🗺️ Detailed Indian Airport & Geography Map")
    st.markdown("Explore domestic flight volumes, delay rates, and traffic density across Indian cities, states, and airports on a detailed interactive base map.")

    df_flights = load_clean_data()
    df_airports = load_airports()

    if df_flights.empty or df_airports.empty:
        st.warning("Data unavailable for geographical mapping.")
        return

    # Filter Controls (Full-width row)
    col_f1, col_f2, col_f3 = st.columns([1, 1.5, 1.5])
    with col_f1:
        map_style_opt = st.selectbox(
            "Base Map Style:",
            options=["open-street-map", "carto-positron"],
            format_func=lambda x: "OpenStreetMap (Detailed Streets & Terrain)" if x == "open-street-map" else "Carto Positron (Detailed Clean Vector)"
        )
    with col_f2:
        min_flights = st.slider("Minimum Flights Cutoff:", min_value=10, max_value=2000, value=100, step=50)
    with col_f3:
        selected_airlines = st.multiselect(
            "Filter Map by Airlines:",
            options=sorted(df_flights['airline_name'].dropna().unique().tolist()),
            default=[]
        )

    filtered_df = df_flights.copy()
    if selected_airlines:
        filtered_df = filtered_df[filtered_df['airline_name'].isin(selected_airlines)]

    # Aggregate and filter by cutoff
    counts = filtered_df['origin_airport'].value_counts()
    valid_airports = counts[counts >= min_flights].index
    filtered_df = filtered_df[filtered_df['origin_airport'].isin(valid_airports)]

    with st.spinner("Rendering detailed Indian geography and airport traffic map..."):
        fig = build_us_map_scatter(df_airports, filtered_df, map_style=map_style_opt, zoom=4.2)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("ℹ️ **Map Features & Detailed Layer Guide**"):
        st.markdown("""
        - **Detailed Base Layer:** Shows Indian state boundaries, major cities (Delhi, Mumbai, Bengaluru, Chennai, Kolkata, Hyderabad), highways, rivers, and topography.
        - **Circle Size:** Proportional to total domestic flight traffic originating from that airport.
        - **Circle Color:** Darker Red indicates higher delay percentage (>15 minute delays).
        - **Hover Tooltip:** Hover over any airport marker to view IATA code, airport name, city, state, flight count, delay %, and average delay in minutes.
        """)

if __name__ == "__main__":
    render_india_map()
