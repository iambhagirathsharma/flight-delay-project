# ✈️ Upgraded Flight Delay Analytics & Prediction Dashboard

A complete, interactive, multi-page Python data science and machine learning dashboard analyzing US domestic flight delays and predicting flight delays (>15 minutes) prior to departure.

---

## 📌 Project Features & Upgrades

1. **Custom Dark Theme & Styling**: Configured via `.streamlit/config.toml` with glassmorphism KPI cards and `streamlit-option-menu` navigation.
2. **Interactive Plotly Visualizations**: Replaced static charts with Plotly `scatter_geo`, interactive bar charts, heatmaps, and gauge indicators.
3. **Multi-Page Application Architecture**:
   - **🏠 Home**: Project background, 5-step pipeline architecture, 4 macro KPI cards, dataset source status banner, and 5 operational insights.
   - **🗺️ US Map**: Interactive Plotly `scatter_geo` map displaying US airports sized by flight volume and color-coded by delay rate with hover cards.
   - **🛫 Route Explorer**: Origin & carrier filters displaying total flight volume, delay %, best/worst departure hours, and hourly delay rate distributions.
   - **🔥 Heatmaps**: Interactive Plotly heatmaps for **Hour x Day-of-Week** and **Carrier x Month** delay rates.
   - **🔮 Predict**: Real-time delay predictor form with a Plotly gauge indicator (Green/Yellow/Red risk zones) and a **Side-by-Side Airline Comparison Tool**.
   - **📦 Batch Predict**: Upload custom flight CSVs, run batch model inference, preview results, and export predictions to CSV.
   - **🧪 Model Lab**: Evaluation matrix comparing **Logistic Regression**, **Random Forest**, and **Gradient Boosting** models with interactive ROC curves, confusion matrices, and a **Live Decision Threshold Tuning Slider**.
   - **📁 Data Explorer**: Multi-column dataset filters, sortable `st.dataframe`, and filtered CSV exporter.

---

## 📁 Project Structure

```text
flight-delay-project/
├── .streamlit/
│   └── config.toml          # Custom dark theme configuration
├── data/                    # CSV datasets (flights, airlines, airports, clean_flights)
├── outputs/                 # Saved models, metrics, ROC curves, and test evaluation objects
│   ├── data_source.txt
│   ├── metrics.csv
│   ├── model.pkl            # Best model (HistGradientBoosting) pipeline
│   └── test_eval_data.joblib
├── pages/                   # Multi-page dashboard views
│   ├── 1_🏠_Home.py
│   ├── 2_🗺️_US_Map.py
│   ├── 3_🛫_Route_Explorer.py
│   ├── 4_🔥_Heatmaps.py
│   ├── 5_🔮_Predict.py
│   ├── 6_📦_Batch_Predict.py
│   ├── 7_🧪_Model_Lab.py
│   └── 8_📁_Data_Explorer.py
├── app.py                   # Main Streamlit router with option-menu sidebar
├── utils.py                 # Shared data loaders, CSS styling & Plotly chart builders
├── get_data.py              # Step 0: Data acquisition & synthetic generator fallback
├── data_prep.py             # Step 1: Data cleaning & leakage prevention
├── eda.ipynb                # Step 2: Exploratory Data Analysis notebook
├── train.py                 # Step 3: Model training (3 models) & evaluation export
├── requirements.txt         # Dependencies with pinned versions
└── README.md                # Documentation
```

---

## 🚀 Installation & Launch Guide

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run data pipeline & model training
python get_data.py
python data_prep.py
python train.py

# 3. Launch Streamlit Multi-Page Dashboard
streamlit run app.py
```
*(If `streamlit` command is not in PATH, use `python -m streamlit run app.py`)*

---

## 📊 Machine Learning Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.5908 | 0.2420 | 0.5996 | 0.3448 | 0.6260 |
| **Random Forest** | 0.6032 | 0.2494 | 0.6022 | 0.3528 | 0.6461 |
| **Gradient Boosting** (Best) | **0.5987** | **0.2539** | **0.6367** | **0.3630** | **0.6586** |

---

## 💡 Key Operational Insights

1. **Evening Escalation:** Delay probability rises from ~6% early morning (06:00) to >25% late evening (18:00–21:00).
2. **Seasonal Peaks:** Delays peak during summer thunderstorm months (June–July) and December winter travel.
3. **Hub Congestion:** Major hub airports (Chicago ORD, Newark EWR, Dallas DFW) experience 2x higher delay rates than regional airports.
4. **Carrier Variance:** Low-cost carriers show higher delay rates than punctual legacy carriers (Alaska AS, Delta DL, Hawaiian HA).
5. **Threshold Trade-offs:** Adjusting the classification threshold from 0.50 to 0.35 increases delay recall to >78% for risk-averse airline operations.
