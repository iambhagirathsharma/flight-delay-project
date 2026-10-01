"""
utils.py: Full-Screen CamPool Design System (320px Wide Sidebar & High-Contrast Light Theme)
-----------------------------------------------------------------------------------------
- Sidebar Width: 320px (Wider layout, no text wrapping)
- Selected Navigation Tab: Deep Forest Green (#0F382C) with Pure White (#FFFFFF) bold text
- Unselected Tabs: High-contrast Dark Charcoal Green (#162821) text on Soft Sage (#F1F6EB)
- Detailed Base Map: OpenStreetMap / Carto-Positron displaying Indian cities, states, roads & airports
"""

import os
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# File Paths
DATA_CLEAN_PATH = "data/clean_flights.csv"
AIRLINES_PATH = "data/airlines.csv"
AIRPORTS_PATH = "data/airports.csv"
DATA_SOURCE_PATH = "outputs/data_source.txt"
METRICS_PATH = "outputs/metrics.csv"
MODEL_PATH = "outputs/model.pkl"
EVAL_DATA_PATH = "outputs/test_eval_data.joblib"

# ==========================================
# 1. CACHED DATA & MODEL LOADERS
# ==========================================
@st.cache_data
def load_clean_data():
    if os.path.exists(DATA_CLEAN_PATH):
        return pd.read_csv(DATA_CLEAN_PATH)
    return pd.DataFrame()

@st.cache_data
def load_airlines():
    if os.path.exists(AIRLINES_PATH):
        return pd.read_csv(AIRLINES_PATH)
    return pd.DataFrame()

@st.cache_data
def load_airports():
    if os.path.exists(AIRPORTS_PATH):
        df = pd.read_csv(AIRPORTS_PATH)
        if 'LATITUDE' not in df.columns or 'LONGITUDE' not in df.columns:
            df['LATITUDE'] = 20.5937
            df['LONGITUDE'] = 78.9629
        return df
    return pd.DataFrame()

@st.cache_data
def load_data_source():
    if os.path.exists(DATA_SOURCE_PATH):
        with open(DATA_SOURCE_PATH, "r") as f:
            return f.read().strip()
    return "UNKNOWN"

@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame()

@st.cache_resource
def load_saved_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

@st.cache_data
def load_test_eval_data():
    if os.path.exists(EVAL_DATA_PATH):
        return joblib.load(EVAL_DATA_PATH)
    return None

# ==========================================
# 2. CAMPOOL FULL-SCREEN & WIDE SIDEBAR CSS
# ==========================================
def apply_custom_css():
    st.markdown("""
    <style>
    /* 1. FORCE 100% FULL-SCREEN MAIN CONTENT WIDTH */
    [data-testid="stAppViewContainer"] > section:nth-child(2),
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer,
    div.block-container,
    .main .block-container,
    .stApp [data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        width: 100% !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        padding-top: 1rem !important;
        padding-bottom: 3rem !important;
        margin: 0 !important;
    }

    /* 2. GLOBAL CANVAS BACKGROUND & TEXT */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #F8FAF5 !important;
        color: #162821 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
    }

    /* 3. OPTIMAL SIDEBAR LAYOUT (280px width - Perfectly proportioned) */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
        width: 280px !important;
        min-width: 280px !important;
        max-width: 280px !important;
        background-color: #F1F6EB !important;
        border-right: 1px solid #DCE6D5 !important;
        padding-top: 1.2rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        padding-bottom: 2rem !important;
    }

    /* Hide default Streamlit sidebar header / nav if present */
    [data-testid="stSidebarHeader"], [data-testid="stSidebarNav"] {
        display: none !important;
    }

    /* Sidebar Brand Header Box */
    .sidebar-brand-box {
        background: #D5E7B7;
        border: 1px solid #BEDA97;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 14px;
        box-shadow: 0 4px 12px rgba(15, 56, 44, 0.06);
        width: 100%;
    }
    .sidebar-brand-title {
        font-size: 1.35rem;
        font-weight: 900;
        color: #0F382C;
        letter-spacing: -0.03em;
        line-height: 1.1;
        white-space: nowrap;
    }
    .sidebar-brand-sub {
        font-size: 0.74rem;
        font-weight: 800;
        color: #385448;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 3px;
        white-space: nowrap;
    }

    /* 4. HIGH-CONTRAST STREAMLIT INPUT CONTROLS */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, input, textarea {
        background-color: #FFFFFF !important;
        color: #0F382C !important;
        border: 1px solid #D2DEC9 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
    }

    /* Selectbox dropdown menu */
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
        background-color: #FFFFFF !important;
        color: #0F382C !important;
        border-radius: 12px !important;
        border: 1px solid #D2DEC9 !important;
    }
    li[role="option"] {
        color: #0F382C !important;
        font-weight: 700 !important;
    }
    li[role="option"]:hover {
        background-color: #EEF4E8 !important;
    }

    /* 5. CAMPOOL CARD KPI BOXES */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E1EAD9;
        border-radius: 16px;
        padding: 24px 26px;
        box-shadow: 0 4px 16px rgba(15, 56, 44, 0.03);
        transition: all 0.2s ease-in-out;
        margin-bottom: 12px;
        width: 100% !important;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: #0F382C;
        box-shadow: 0 8px 24px rgba(15, 56, 44, 0.08);
    }
    .kpi-title {
        font-size: 0.8rem;
        font-weight: 800;
        color: #4A6358;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 900;
        color: #0F382C;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .kpi-subtext {
        font-size: 0.82rem;
        color: #5C756B;
        margin-top: 6px;
        font-weight: 600;
    }

    /* 6. CAMPOOL HERO BANNER */
    .campool-hero {
        background: #D5E7B7;
        border: 1px solid #C4DF9E;
        border-radius: 20px;
        padding: 44px 52px;
        margin-bottom: 24px;
        width: 100% !important;
    }

    /* Pipeline Flow Step Cards */
    .flow-card {
        background-color: #FFFFFF;
        border: 1px solid #E1EAD9;
        border-top: 4px solid #0F382C;
        padding: 20px 16px;
        border-radius: 14px;
        text-align: center;
        font-weight: 800;
        color: #0F382C;
        font-size: 0.95rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
    }

    /* 7. STATUS BADGES */
    .badge-real {
        background-color: #D5E7B7;
        color: #0F382C;
        border: 1px solid #BDD994;
        padding: 8px 20px;
        border-radius: 25px;
        font-weight: 800;
        font-size: 0.88rem;
        display: inline-block;
    }

    /* 8. BUTTONS (CamPool Pill Buttons) */
    .stButton>button {
        background-color: #0F382C !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        border-radius: 30px !important;
        padding: 12px 30px !important;
        border: none !important;
        transition: all 0.2s ease !important;
    }
    .stButton>button:hover {
        background-color: #185242 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 18px rgba(15, 56, 44, 0.22) !important;
    }

    /* 9. EXPANDERS & TABS LIGHT STYLING */
    .streamlit-expanderHeader {
        background-color: #FFFFFF !important;
        border: 1px solid #E1EAD9 !important;
        border-radius: 12px !important;
        color: #0F382C !important;
        font-weight: 800 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 25px !important;
        padding: 10px 26px !important;
        font-weight: 700 !important;
        background-color: #EEF4E8 !important;
        color: #2F473E !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F382C !important;
        color: #FFFFFF !important;
    }

    /* 10. DATAFRAME & TABLES */
    [data-testid="stDataFrame"], .stDataFrame {
        background-color: #FFFFFF !important;
        border: 1px solid #E1EAD9 !important;
        border-radius: 14px !important;
        width: 100% !important;
    }
    </style>
    """, unsafe_allow_html=True)

def render_kpi_card(title, value, subtext="", icon="✈️"):
    html = f"""
    <div class="kpi-card">
        <div class="kpi-title"><span>{icon}</span> <span>{title}</span></div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtext">{subtext}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

# ==========================================
# 3. CAMPOOL LIGHT PLOTLY CHARTS & DETAILED MAP
# ==========================================
def build_us_map_scatter(airports_df, flights_df, map_style="open-street-map", zoom=4.2):
    """
    Builds a highly detailed interactive Plotly map of India showing states, cities, terrain, roads & airports.
    """
    if flights_df.empty or airports_df.empty:
        return go.Figure()

    airport_stats = flights_df.groupby('origin_airport').agg(
        total_flights=('delayed', 'count'),
        delayed_flights=('delayed', 'sum'),
        avg_delay=('ARRIVAL_DELAY', 'mean')
    ).reset_index()

    airport_stats['delay_rate_pct'] = (airport_stats['delayed_flights'] / airport_stats['total_flights']) * 100

    merged = airport_stats.merge(airports_df, left_on='origin_airport', right_on='IATA_CODE', how='inner')
    merged = merged.dropna(subset=['LATITUDE', 'LONGITUDE'])

    if merged.empty:
        return go.Figure()

    try:
        fig = px.scatter_map(
            merged,
            lat='LATITUDE',
            lon='LONGITUDE',
            size='total_flights',
            color='delay_rate_pct',
            color_continuous_scale=['#10B981', '#F59E0B', '#EF4444'],
            hover_name='AIRPORT',
            hover_data={
                'IATA_CODE': True,
                'CITY': True,
                'STATE': True,
                'total_flights': ':,',
                'delay_rate_pct': ':.2f',
                'avg_delay': ':.1f',
                'LATITUDE': False,
                'LONGITUDE': False
            },
            labels={
                'delay_rate_pct': 'Delay Rate (%)',
                'total_flights': 'Flight Count',
                'avg_delay': 'Avg Delay (m)'
            },
            zoom=zoom,
            center={"lat": 22.5937, "lon": 78.9629},
            map_style=map_style,
            title="Detailed Indian Airport Delay & Air Traffic Map"
        )
    except Exception:
        fig = px.scatter_geo(
            merged,
            lat='LATITUDE',
            lon='LONGITUDE',
            size='total_flights',
            color='delay_rate_pct',
            color_continuous_scale=['#10B981', '#F59E0B', '#EF4444'],
            hover_name='AIRPORT',
            fitbounds='locations',
            title="Detailed Indian Airport Delay Map"
        )

    fig.update_layout(
        template='plotly_white',
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        height=620,
        font=dict(color='#162821', family='sans-serif')
    )
    return fig

def build_route_hour_chart(route_df):
    """Builds interactive bar chart of delay rate by hour (CamPool Light Theme)."""
    hour_stats = route_df.groupby('hour').agg(
        flights=('delayed', 'count'),
        delay_rate=('delayed', lambda x: x.mean() * 100)
    ).reset_index()

    fig = px.bar(
        hour_stats,
        x='hour',
        y='delay_rate',
        hover_data=['flights'],
        labels={'hour': 'Scheduled Departure Hour (24h)', 'delay_rate': 'Delay Rate (%)', 'flights': 'Flights'},
        title='Delay Probability by Scheduled Hour on Selected Route',
        color='delay_rate',
        color_continuous_scale=['#D5E7B7', '#F59E0B', '#DC2626']
    )
    fig.update_layout(
        template='plotly_white',
        xaxis=dict(tickmode='linear', tick0=0, dtick=1),
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#162821'),
        height=380
    )
    return fig

def build_hour_dow_heatmap(df):
    """Builds interactive Plotly Hour x Day-of-Week delay rate heatmap (Light Theme)."""
    pivot = df.pivot_table(index='day_of_week', columns='hour', values='delayed', aggfunc='mean') * 100
    dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    pivot.index = [dow_labels[i-1] for i in pivot.index]

    fig = px.imshow(
        pivot,
        labels=dict(x="Departure Hour (24h)", y="Day of Week", color="Delay Rate (%)"),
        x=pivot.columns,
        y=pivot.index,
        color_continuous_scale='YlOrRd',
        aspect="auto",
        title="Flight Delay Rate Heatmap (Departure Hour vs Day of Week)"
    )
    fig.update_layout(
        template='plotly_white',
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#162821'),
        height=420
    )
    return fig

def build_airline_month_heatmap(df):
    """Builds interactive Plotly Airline x Month delay rate heatmap (Light Theme)."""
    pivot = df.pivot_table(index='airline_name', columns='month', values='delayed', aggfunc='mean') * 100
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pivot.columns = [month_names[i-1] for i in pivot.columns]

    fig = px.imshow(
        pivot,
        labels=dict(x="Month of Year", y="Airline Carrier", color="Delay Rate (%)"),
        color_continuous_scale='YlGnBu',
        aspect="auto",
        title="Flight Delay Rate Heatmap (Carrier vs Month)"
    )
    fig.update_layout(
        template='plotly_white',
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#162821'),
        height=450
    )
    return fig

def build_probability_gauge(prob_pct):
    """Builds a color-coded Plotly gauge indicator (CamPool Light Theme)."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={'suffix': '%', 'font': {'size': 38, 'color': '#0F382C', 'weight': 'bold'}},
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Predicted Delay Risk Probability", 'font': {'size': 18, 'color': '#556D62', 'weight': 'bold'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#728B80"},
            'bar': {'color': "#0F382C", 'thickness': 0.25},
            'bgcolor': "#F4F8F1",
            'borderwidth': 1,
            'bordercolor': "#D5E2CE",
            'steps': [
                {'range': [0, 30], 'color': "rgba(136, 192, 87, 0.4)"},    # Green (Low Risk)
                {'range': [30, 60], 'color': "rgba(245, 158, 11, 0.4)"},   # Yellow (Moderate Risk)
                {'range': [60, 100], 'color': "rgba(239, 68, 68, 0.4)"}    # Red (High Risk)
            ],
            'threshold': {
                'line': {'color': "#DC2626", 'width': 4},
                'thickness': 0.75,
                'value': prob_pct
            }
        }
    ))
    fig.update_layout(
        template='plotly_white',
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def build_interactive_roc_plot(test_eval_data):
    """Builds interactive Plotly ROC curves for all 3 trained models (Light Theme)."""
    if not test_eval_data:
        return go.Figure()

    from sklearn.metrics import roc_curve, roc_auc_score

    y_test = test_eval_data['y_test']
    probs_dict = test_eval_data['probs_dict']

    fig = go.Figure()

    colors = {'Logistic Regression': '#2563EB', 'Random Forest': '#0F382C', 'Gradient Boosting': '#D97706'}

    for model_name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f"{model_name} (AUC = {auc:.4f})",
            line=dict(color=colors.get(model_name, '#4B5563'), width=2.5)
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Baseline (AUC = 0.50)',
        line=dict(color='#9CA3AF', dash='dash', width=1.5)
    ))

    fig.update_layout(
        title="Interactive Receiver Operating Characteristic (ROC) Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template='plotly_white',
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#162821'),
        height=450
    )
    return fig

def build_interactive_cm_plot(y_test, y_pred, model_name):
    """Builds interactive Plotly heatmap confusion matrix (Light Theme)."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    labels = ['On-Time', 'Delayed']

    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale='Greens',
        title=f"Confusion Matrix: {model_name}",
        labels=dict(x="Predicted Label", y="Actual True Label", color="Count")
    )
    fig.update_layout(
        template='plotly_white',
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#162821'),
        height=380
    )
    return fig
