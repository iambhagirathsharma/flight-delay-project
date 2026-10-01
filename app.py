"""
app.py: Main Entry Point & Sidebar Navigation (320px Wide & Ultra High-Contrast Navigation)
------------------------------------------------------------------------------------------
"""

import importlib
import streamlit as st
from utils import apply_custom_css, load_data_source

# Streamlit Page Setup (Wide Layout)
st.set_page_config(
    page_title="FlightPool India | Domestic Aviation Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Full-Screen CamPool CSS Rules
apply_custom_css()

# Import Option Menu safely
try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except ImportError:
    HAS_OPTION_MENU = False

# Sidebar Navigation (CamPool High Contrast Design)
with st.sidebar:
    # Brand Header Box
    st.markdown("""
    <div class="sidebar-brand-box">
        <div style="font-size: 30px;">🛫</div>
        <div>
            <div class="sidebar-brand-title">FlightPool</div>
            <div class="sidebar-brand-sub">Indian Aviation System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    data_source = load_data_source()
    st.markdown(f'<div style="font-size: 0.78rem; font-weight: 800; color: #355045; margin-bottom: 16px; padding-left: 4px; text-transform: uppercase;">DATA SOURCE: <span style="color: #0F382C; font-weight: 900;">{data_source}</span></div>', unsafe_allow_html=True)

    page_options = [
        "Home",
        "India Map",
        "Route Explorer",
        "Heatmaps",
        "Predict Delay",
        "Batch Predict",
        "Model Lab",
        "Data Explorer"
    ]

    page_icons = [
        "house-door-fill",
        "geo-alt-fill",
        "airplane-engines-fill",
        "fire",
        "magic",
        "boxes",
        "cpu-fill",
        "table"
    ]

    if HAS_OPTION_MENU:
        selected_page = option_menu(
            menu_title=None,
            options=page_options,
            icons=page_icons,
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#F1F6EB"},
                "icon": {"color": "#0F382C", "font-size": "17px"},
                "nav-link": {
                    "font-size": "14px",
                    "text-align": "left",
                    "margin": "4px 0px",
                    "padding": "10px 14px",
                    "color": "#162821",
                    "border-radius": "12px",
                    "font-weight": "700",
                    "white-space": "nowrap",
                    "--hover-color": "#DFEAD6"
                },
                "nav-link-selected": {
                    "background-color": "#0F382C !important",  # Deep Forest Green
                    "color": "#FFFFFF !important",  # Bright Pure White
                    "font-weight": "800",
                    "border-radius": "14px",
                    "box-shadow": "0 4px 14px rgba(15, 56, 44, 0.25)"
                },
            }
        )
    else:
        selected_page = st.radio("Navigation:", page_options)

    # Sidebar Quick Info Box at bottom to utilize vertical space gracefully
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background-color: #E2ECDA; padding: 16px; border-radius: 16px; text-align: left; border: 1px solid #CFDFB6;">
        <div style="font-size: 0.85rem; font-weight: 800; color: #0F382C; margin-bottom: 4px;">✈️ FlightPool India v2.0</div>
        <div style="font-size: 0.76rem; color: #3B574B; line-height: 1.45; font-weight: 700;">
            • 200,000 Indian Domestic Flights<br>
            • 30 Airport Hubs & 8 Carriers<br>
            • Gradient Boosting ML Pipeline
        </div>
    </div>
    """, unsafe_allow_html=True)

# Route to corresponding Page
page_map = {
    "Home": ("pages.1_🏠_Home", "render_home"),
    "India Map": ("pages.2_🗺️_India_Map", "render_india_map"),
    "Route Explorer": ("pages.3_🛫_Route_Explorer", "render_route_explorer"),
    "Heatmaps": ("pages.4_🔥_Heatmaps", "render_heatmaps"),
    "Predict Delay": ("pages.5_🔮_Predict", "render_predict"),
    "Batch Predict": ("pages.6_📦_Batch_Predict", "render_batch_predict"),
    "Model Lab": ("pages.7_🧪_Model_Lab", "render_model_lab"),
    "Data Explorer": ("pages.8_📁_Data_Explorer", "render_data_explorer")
}

mod_path, func_name = page_map[selected_page]

try:
    mod = importlib.import_module(mod_path)
    render_func = getattr(mod, func_name)
    render_func()
except Exception as e:
    st.error(f"Error loading page '{selected_page}': {e}")
