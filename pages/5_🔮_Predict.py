"""
Page 5: Real-Time Delay Predictor & Airline Comparison (CamPool Light Edition)
-----------------------------------------------------------------------------
"""

import streamlit as st
import pandas as pd
from utils import (
    apply_custom_css, load_clean_data, load_saved_model, build_probability_gauge, render_kpi_card
)

def render_predict():
    apply_custom_css()

    st.title("🔮 Real-Time Indian Flight Delay Predictor")
    st.markdown("Predict delay risks for domestic Indian flights using trained Machine Learning models and compare competing Indian airlines side-by-side.")

    df_flights = load_clean_data()
    model = load_saved_model()

    if model is None:
        st.error("Saved Machine Learning model ('outputs/model.pkl') not loaded. Run train.py first.")
        return

    if not df_flights.empty:
        airline_options = sorted(df_flights['airline'].unique().tolist())
        airport_options = sorted(df_flights['origin_airport'].unique().tolist())
        airline_name_map = dict(zip(df_flights['airline'], df_flights['airline_name']))
    else:
        airline_options = ['6E', 'AI', 'SG', 'UK', 'QP', 'IX']
        airport_options = ['DEL', 'BOM', 'BLR', 'MAA', 'CCU', 'HYD']
        airline_name_map = {
            '6E': 'IndiGo', 'AI': 'Air India', 'SG': 'SpiceJet',
            'UK': 'Vistara', 'QP': 'Akasa Air', 'IX': 'Air India Express'
        }

    tab_pred, tab_comp = st.tabs(["🔮 Single Flight Prediction", "⚖️ Compare Two Airlines"])

    # ==========================================
    # TAB 1: SINGLE PREDICTION
    # ==========================================
    with tab_pred:
        st.markdown("""
        <div style="background-color: #FFFFFF; border: 1px solid #E1EAD9; border-radius: 16px; padding: 24px 28px; margin-bottom: 24px; box-shadow: 0 4px 16px rgba(15, 56, 44, 0.03);">
            <div style="font-size: 1.1rem; font-weight: 800; color: #0F382C; margin-bottom: 4px;">Flight Itinerary Parameters</div>
            <div style="font-size: 0.85rem; color: #556D62;">Select departure carrier, origin airport, travel month, day of week, and departure hour.</div>
        </div>
        """, unsafe_allow_html=True)

        with st.form("single_predict_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                airline = st.selectbox(
                    "Indian Airline Carrier:",
                    options=airline_options,
                    format_func=lambda x: f"{x} - {airline_name_map.get(x, x)}"
                )
                origin = st.selectbox("Origin Indian Airport:", options=airport_options)
                month = st.slider("Month of Travel:", min_value=1, max_value=12, value=12)

            with col_b:
                dow_labels = {1:'Monday', 2:'Tuesday', 3:'Wednesday', 4:'Thursday', 5:'Friday', 6:'Saturday', 7:'Sunday'}
                dow_str = st.selectbox("Day of Week:", options=list(dow_labels.values()))
                day_of_week = [k for k, v in dow_labels.items() if v == dow_str][0]

                hour = st.slider("Scheduled Departure Hour (24h):", min_value=0, max_value=23, value=18)
                distance = st.number_input("Flight Distance (km/miles):", min_value=100, max_value=3000, value=1150, step=50)

            submit_btn = st.form_submit_button("🚀 Compute Delay Probability", use_container_width=True)

        if submit_btn:
            input_df = pd.DataFrame([{
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month,
                'distance': float(distance),
                'airline': airline,
                'origin_airport': origin
            }])

            with st.spinner("Calculating Indian domestic ML delay risk..."):
                prob_pct = model.predict_proba(input_df)[0][1] * 100
                pred = model.predict(input_df)[0]

            st.markdown("### Prediction Results")
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.plotly_chart(build_probability_gauge(prob_pct), use_container_width=True)

            with res_col2:
                st.markdown("<br>", unsafe_allow_html=True)
                if pred == 1:
                    st.error("⚠️ **HIGH DELAY RISK DETECTED**")
                    st.markdown(f"**Classification:** Flight is predicted to experience an **Arrival Delay > 15 Minutes** ({prob_pct:.1f}% probability).")
                    st.markdown("💡 **Recommendation:** Allow extra buffer time for airport boarding or consider booking an earlier morning flight.")
                else:
                    st.success("✅ **ON-TIME FLIGHT PREDICTED**")
                    st.markdown(f"**Classification:** Flight is predicted to land **On-Time or with minimal delay** ({prob_pct:.1f}% risk).")
                    st.markdown("💡 **Recommendation:** Flight schedule appears optimal based on historical Indian domestic patterns.")

    # ==========================================
    # TAB 2: COMPARE TWO AIRLINES SIDE-BY-SIDE
    # ==========================================
    with tab_comp:
        st.markdown("""
        <div style="background-color: #FFFFFF; border: 1px solid #E1EAD9; border-radius: 16px; padding: 24px 28px; margin-bottom: 24px; box-shadow: 0 4px 16px rgba(15, 56, 44, 0.03);">
            <div style="font-size: 1.1rem; font-weight: 800; color: #0F382C; margin-bottom: 4px;">Side-by-Side Airline Comparison</div>
            <div style="font-size: 0.85rem; color: #556D62;">Compare delay risks between two competing Indian carriers (e.g. IndiGo vs Air India) for identical itineraries.</div>
        </div>
        """, unsafe_allow_html=True)

        with st.form("compare_airlines_form"):
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                airline_a = st.selectbox("Select Airline A:", options=airline_options, index=0, format_func=lambda x: f"{x} - {airline_name_map.get(x, x)}")
                airline_b = st.selectbox("Select Airline B:", options=airline_options, index=1 if len(airline_options)>1 else 0, format_func=lambda x: f"{x} - {airline_name_map.get(x, x)}")
                origin_c = st.selectbox("Origin Airport:", options=airport_options, key="comp_origin")

            with comp_col2:
                month_c = st.slider("Month:", min_value=1, max_value=12, value=12, key="comp_month")
                dow_c_str = st.selectbox("Day of Week:", options=list(dow_labels.values()), key="comp_dow")
                dow_c = [k for k, v in dow_labels.items() if v == dow_c_str][0]
                hour_c = st.slider("Departure Hour:", min_value=0, max_value=23, value=18, key="comp_hour")
                dist_c = st.number_input("Distance:", min_value=100, max_value=3000, value=1150, step=50, key="comp_dist")

            comp_btn = st.form_submit_button("⚖️ Compare Both Indian Airlines", use_container_width=True)

        if comp_btn:
            df_a = pd.DataFrame([{
                'hour': hour_c, 'day_of_week': dow_c, 'month': month_c,
                'distance': float(dist_c), 'airline': airline_a, 'origin_airport': origin_c
            }])
            df_b = pd.DataFrame([{
                'hour': hour_c, 'day_of_week': dow_c, 'month': month_c,
                'distance': float(dist_c), 'airline': airline_b, 'origin_airport': origin_c
            }])

            prob_a = model.predict_proba(df_a)[0][1] * 100
            prob_b = model.predict_proba(df_b)[0][1] * 100

            st.markdown("### Comparison Results")
            out_col1, out_col2 = st.columns(2)

            name_a = airline_name_map.get(airline_a, airline_a)
            name_b = airline_name_map.get(airline_b, airline_b)

            with out_col1:
                render_kpi_card(f"Airline A ({airline_a})", f"{prob_a:.1f}%", f"{name_a} Delay Risk", "✈️")
                st.plotly_chart(build_probability_gauge(prob_a), use_container_width=True, key="gauge_a")

            with out_col2:
                render_kpi_card(f"Airline B ({airline_b})", f"{prob_b:.1f}%", f"{name_b} Delay Risk", "✈️")
                st.plotly_chart(build_probability_gauge(prob_b), use_container_width=True, key="gauge_b")

            if prob_a < prob_b:
                st.success(f"🏆 **Recommended Choice:** **{name_a} ({airline_a})** has a lower predicted delay risk ({prob_a:.1f}% vs {prob_b:.1f}%).")
            elif prob_b < prob_a:
                st.success(f"🏆 **Recommended Choice:** **{name_b} ({airline_b})** has a lower predicted delay risk ({prob_b:.1f}% vs {prob_a:.1f}%).")
            else:
                st.info(f"⚖️ Both airlines present an equal predicted delay risk ({prob_a:.1f}%).")

if __name__ == "__main__":
    render_predict()
