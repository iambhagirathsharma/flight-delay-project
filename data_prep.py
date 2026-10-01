"""
STEP 1: Data Preparation Script (data_prep.py)
-----------------------------------------------
This script cleans and pre-processes the flight dataset for machine learning.

Pipeline Steps:
1. Load raw flight data and airline reference metadata.
2. Sample up to 200,000 rows randomly (random_state=42) for fast, predictable execution.
3. Drop cancelled and diverted flights (since delayed status does not apply to non-completed flights).
4. Extract the scheduled departure hour (0-23) from SCHEDULED_DEPARTURE (HHMM).
5. Create binary target variable: delayed = 1 if ARRIVAL_DELAY > 15 mins, else 0.
6. Merge full airline names from airlines.csv for user-friendly UI display.
7. Save pre-processed dataset to 'data/clean_flights.csv'.

IMPORTANT NOTE ON PREVENTING DATA LEAKAGE:
------------------------------------------
Do NOT use DEPARTURE_DELAY, TAXI_OUT, WHEELS_OFF, ELAPSED_TIME, AIR_TIME, TAXI_IN,
or any post-departure columns as model features!
Including DEPARTURE_DELAY causes severe DATA LEAKAGE because departure delay occurs AFTER
a passenger has booked a flight and after scheduling. At pre-flight prediction time
(when a passenger or system asks "will my scheduled flight be delayed?"), the actual departure
delay is unknown. Models trained with DEPARTURE_DELAY would artificially achieve ~95%+ accuracy
by simply reading the departure delay, rendering the model useless for true advance predictions.
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = "data"
RAW_FLIGHTS_PATH = os.path.join(DATA_DIR, "flights.csv")
AIRLINES_PATH = os.path.join(DATA_DIR, "airlines.csv")
CLEAN_FLIGHTS_PATH = os.path.join(DATA_DIR, "clean_flights.csv")

def extract_hour(sched_dep):
    """
    Extracts 24-hour hour integer from HHMM format integer/string.
    Examples: 1730 -> 17, 805 -> 8, 45 -> 0, 2400 -> 0.
    """
    try:
        val = int(sched_dep)
        hour = val // 100
        return hour % 24
    except Exception:
        return np.nan

def clean_data(max_rows=200000, random_state=42):
    print("=" * 60)
    print("STEP 1: Data Preparation & Feature Engineering")
    print("=" * 60)

    if not os.path.exists(RAW_FLIGHTS_PATH):
        raise FileNotFoundError(f"Missing {RAW_FLIGHTS_PATH}. Run get_data.py first.")

    print("Loading raw flight dataset...")
    df_raw = pd.read_csv(RAW_FLIGHTS_PATH, low_memory=False)
    print(f"Raw dataset shape: {df_raw.shape}")

    # Random sampling if > max_rows
    if len(df_raw) > max_rows:
        print(f"Sampling {max_rows:,} rows from {len(df_raw):,} total rows (random_state={random_state})...")
        df = df_raw.sample(n=max_rows, random_state=random_state).copy()
    else:
        df = df_raw.copy()

    # Filter out cancelled and diverted flights
    print("Filtering out cancelled (CANCELLED==1) and diverted (DIVERTED==1) flights...")
    df = df[(df['CANCELLED'] == 0) & (df['DIVERTED'] == 0)].copy()
    print(f"Shape after filtering cancelled/diverted: {df.shape}")

    # Handle missing values in essential target/feature columns
    critical_cols = ['SCHEDULED_DEPARTURE', 'ARRIVAL_DELAY', 'AIRLINE', 'ORIGIN_AIRPORT', 'DAY_OF_WEEK', 'MONTH', 'DISTANCE']
    initial_len = len(df)
    df = df.dropna(subset=critical_cols).copy()
    print(f"Dropped {initial_len - len(df):,} rows with missing critical values.")

    # Feature Engineering
    print("Extracting departure hour from SCHEDULED_DEPARTURE...")
    df['hour'] = df['SCHEDULED_DEPARTURE'].apply(extract_hour)
    df = df.dropna(subset=['hour']).copy()
    df['hour'] = df['hour'].astype(int)

    # Standardize column naming convention
    df['day_of_week'] = df['DAY_OF_WEEK'].astype(int)
    df['month'] = df['MONTH'].astype(int)
    df['distance'] = df['DISTANCE'].astype(float)
    df['airline'] = df['AIRLINE'].astype(str)
    df['origin_airport'] = df['ORIGIN_AIRPORT'].astype(str)

    # Binary target variable: 1 if arrival delay > 15 minutes, else 0
    df['delayed'] = (df['ARRIVAL_DELAY'] > 15).astype(int)

    # Merge full airline names if airlines.csv is available
    if os.path.exists(AIRLINES_PATH):
        df_airlines = pd.read_csv(AIRLINES_PATH)
        # Rename column if needed
        if 'IATA_CODE' in df_airlines.columns:
            df_airlines = df_airlines.rename(columns={'IATA_CODE': 'airline', 'AIRLINE': 'airline_name'})
        elif 'AIRLINE' in df_airlines.columns and 'AIRLINE_NAME' in df_airlines.columns:
            df_airlines = df_airlines.rename(columns={'AIRLINE': 'airline', 'AIRLINE_NAME': 'airline_name'})
        
        df = df.merge(df_airlines[['airline', 'airline_name']], on='airline', how='left')
        # Fill any unmapped airline names with code
        df['airline_name'] = df['airline_name'].fillna(df['airline'])
    else:
        df['airline_name'] = df['airline']

    # Select final clean dataset columns
    clean_cols = [
        'year' if 'YEAR' in df.columns else 'YEAR',
        'month', 'day_of_week', 'hour', 'airline', 'airline_name',
        'origin_airport', 'distance', 'ARRIVAL_DELAY', 'delayed'
    ]
    # Keep columns present in df
    clean_cols = [c for c in clean_cols if c in df.columns]
    df_clean = df[clean_cols].copy()

    # Save clean flights dataset
    df_clean.to_csv(CLEAN_FLIGHTS_PATH, index=False)
    print(f"Saved cleaned dataset ({len(df_clean):,} rows, {len(df_clean.columns)} columns) to {CLEAN_FLIGHTS_PATH}")

    # Summary statistics
    delay_rate = df_clean['delayed'].mean() * 100
    avg_delay = df_clean['ARRIVAL_DELAY'].mean()
    print("-" * 60)
    print(f"Data Prep Summary:")
    print(f"  - Total Cleaned Flights: {len(df_clean):,}")
    print(f"  - Delayed Flights (>15m): {df_clean['delayed'].sum():,} ({delay_rate:.2f}%)")
    print(f"  - Average Arrival Delay: {avg_delay:.2f} minutes")
    print("=" * 60)

if __name__ == "__main__":
    clean_data()
