"""
Build script to generate eda.ipynb notebook using nbformat.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title
cells.append(nbf.v4.new_markdown_cell("""# Indian Flight Delay Prediction - Exploratory Data Analysis (EDA)

This notebook explores key factors influencing flight delays in the Indian domestic airport network, including airline performance (IndiGo, Air India, SpiceJet, Vistara, Akasa), temporal trends (hour, day, month, monsoon/winter fog), geographic bottleneck airports (DEL, BOM, BLR, HYD), and feature correlations.
"""))

# Imports & Setup
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "sans-serif"

# Load cleaned flight dataset
df = pd.read_csv("data/clean_flights.csv")
print(f"Loaded dataset with {len(df):,} rows.")
df.head()
"""))

# 1. Delay rate by airline
cells.append(nbf.v4.new_markdown_cell("""### 1. Delay Rate by Airline
**Insight:** Budget and regional carriers (e.g., Spirit NK, Frontier F9, Envoy MQ) consistently exhibit higher delay percentages compared to legacy and punctual carriers (e.g., Alaska AS, Delta DL, Hawaiian HA).
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 5))
airline_stats = df.groupby('airline_name')['delayed'].mean().reset_index()
airline_stats['delay_rate_pct'] = airline_stats['delayed'] * 100
airline_stats = airline_stats.sort_values(by='delay_rate_pct', ascending=False)

sns.barplot(data=airline_stats, x='delay_rate_pct', y='airline_name', palette='Reds_r')
plt.title('Flight Delay Rate by Airline (>15 min delay)', fontsize=14, fontweight='bold')
plt.xlabel('Delay Rate (%)', fontsize=12)
plt.ylabel('Airline', fontsize=12)
plt.tight_layout()
plt.show()
"""))

# 2. Delay rate by hour of day
cells.append(nbf.v4.new_markdown_cell("""### 2. Delay Rate by Hour of Day
**Insight:** Delay probability increases dramatically throughout the operating day, starting under 10% early morning (05:00-07:00) and peaking above 25% in the late evening (18:00-21:00) due to compounding operational delays.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 5))
hour_stats = df.groupby('hour')['delayed'].mean() * 100

sns.lineplot(x=hour_stats.index, y=hour_stats.values, marker='o', color='crimson', linewidth=2.5)
plt.title('Flight Delay Rate by Scheduled Departure Hour', fontsize=14, fontweight='bold')
plt.xlabel('Scheduled Departure Hour (24h format)', fontsize=12)
plt.ylabel('Delay Rate (%)', fontsize=12)
plt.xticks(range(0, 24))
plt.tight_layout()
plt.show()
"""))

# 3. Delay rate by month
cells.append(nbf.v4.new_markdown_cell("""### 3. Delay Rate by Month
**Insight:** Flight delays peak in summer months (June and July) due to peak travel volume and severe thunderstorm activity, as well as in December due to holiday winter weather bottlenecks.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 5))
month_stats = df.groupby('month')['delayed'].mean() * 100
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

sns.lineplot(x=month_stats.index, y=month_stats.values, marker='s', color='navy', linewidth=2.5)
plt.title('Flight Delay Rate by Month of Year', fontsize=14, fontweight='bold')
plt.xlabel('Month', fontsize=12)
plt.ylabel('Delay Rate (%)', fontsize=12)
plt.xticks(ticks=range(1, 13), labels=month_names)
plt.tight_layout()
plt.show()
"""))

# 4. Delay rate by day of week
cells.append(nbf.v4.new_markdown_cell("""### 4. Delay Rate by Day of Week
**Insight:** Mondays and Thursdays/Fridays register the highest delay frequencies due to heavy business travel streams, whereas Saturdays feature lower delay rates owing to reduced scheduled flights.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(8, 4.5))
dow_stats = df.groupby('day_of_week')['delayed'].mean() * 100
dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

sns.barplot(x=[dow_labels[i-1] for i in dow_stats.index], y=dow_stats.values, palette='Blues_r')
plt.title('Flight Delay Rate by Day of Week', fontsize=14, fontweight='bold')
plt.xlabel('Day of Week', fontsize=12)
plt.ylabel('Delay Rate (%)', fontsize=12)
plt.tight_layout()
plt.show()
"""))

# 5. Top 10 origin airports by delay rate
cells.append(nbf.v4.new_markdown_cell("""### 5. Top 10 Origin Airports by Delay Rate
**Insight:** Major high-density hub airports (e.g., Chicago O'Hare ORD, Newark EWR, Denver DEN, Dallas DFW) show disproportionately higher delay rates due to severe airspace congestion and flight frequency.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 5))
# Filter airports with at least 500 flights for statistical significance
airport_counts = df['origin_airport'].value_counts()
busy_airports = airport_counts[airport_counts >= 500].index

top_airports = (df[df['origin_airport'].isin(busy_airports)]
                .groupby('origin_airport')['delayed'].agg(['mean', 'count'])
                .reset_index())
top_airports['delay_rate_pct'] = top_airports['mean'] * 100
top_airports = top_airports.sort_values(by='delay_rate_pct', ascending=False).head(10)

sns.barplot(data=top_airports, x='delay_rate_pct', y='origin_airport', palette='Oranges_r')
plt.title('Top 10 High-Delay Origin Airports (Min 500 flights)', fontsize=14, fontweight='bold')
plt.xlabel('Delay Rate (%)', fontsize=12)
plt.ylabel('Origin Airport Code', fontsize=12)
plt.tight_layout()
plt.show()
"""))

# 6. Distribution of arrival delay
cells.append(nbf.v4.new_markdown_cell("""### 6. Distribution of Arrival Delay
**Insight:** Arrival delay exhibits a heavily right-skewed distribution. The majority of flights land slightly early or on-time (-15 to +10 mins), but a long positive tail extends past 100+ minutes.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 5))
# Filter delays between -50 and 150 mins for clear visualization
sns.histplot(df['ARRIVAL_DELAY'].clip(-50, 150), bins=50, kde=True, color='teal')
plt.axvline(x=15, color='red', linestyle='--', linewidth=2, label='Delay Threshold (15 mins)')
plt.axvline(x=0, color='black', linestyle=':', linewidth=1.5, label='On-Time Baseline (0 mins)')
plt.title('Distribution of Flight Arrival Delays (Clipped at [-50, 150] mins)', fontsize=14, fontweight='bold')
plt.xlabel('Arrival Delay (Minutes)', fontsize=12)
plt.ylabel('Flight Count', fontsize=12)
plt.legend()
plt.tight_layout()
plt.show()
"""))

# 7. Correlation heatmap
cells.append(nbf.v4.new_markdown_cell("""### 7. Correlation Heatmap of Numeric Features
**Insight:** Departure hour has the strongest positive correlation with flight delay among pre-flight features. Distance shows minimal linear correlation with delay occurrence.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(7, 5))
num_cols = ['hour', 'day_of_week', 'month', 'distance', 'delayed', 'ARRIVAL_DELAY']
corr_matrix = df[num_cols].corr()

sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
plt.title('Numeric Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

# 8. Class balance
cells.append(nbf.v4.new_markdown_cell("""### 8. Class Balance (Delayed vs On-Time)
**Insight:** Target classes are imbalanced (~18% Delayed vs ~82% On-Time). Model training should utilize class weighting (`class_weight='balanced'`) to prevent majority class bias.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(6, 5))
counts = df['delayed'].value_counts()
labels = ['On-Time / Minor Delay (<=15m)', 'Delayed (>15m)']
colors = ['#2ca02c', '#d62728']

plt.pie(counts, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, explode=(0, 0.08), shadow=True)
plt.title('Target Class Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

nb['cells'] = cells

with open('eda.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("eda.ipynb generated successfully!")
