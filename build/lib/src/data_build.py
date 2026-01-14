"""
data_build.py

Responsibility:
1. Load raw data from data/raw (if exists).
2. If raw data missing, generate MOCK data (for sprint velocity).
3. Clean/Align timestamps.
4. Save to data/processed/dataset.csv.
"""

import pandas as pd
import numpy as np
import yaml
import os
from datetime import datetime

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def generate_mock_data(config):
    """
    Generates synthetic data for:
    - Nominal Rate (SHIBOR 3M proxy)
    - Inflation (CPI YoY)
    - REER Change
    - Reserves Change
    """
    print("Generating MOCK data...")
    start_date = config["data"]["start_date"]
    end_date = config["data"]["end_date"]
    freq = config["data"]["freq"]
    
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    n = len(dates)
    np.random.seed(42)

    # 1. Nominal Rate (Mean ~ 3%, persistent)
    # AR(1) process
    nominal = np.zeros(n)
    nominal[0] = 3.0
    for t in range(1, n):
        nominal[t] = 0.95 * nominal[t-1] + 0.05 * 3.0 + np.random.normal(0, 0.2)
    
    # 2. Inflation (Mean ~ 2%, persistent)
    inflation = np.zeros(n)
    inflation[0] = 2.0
    for t in range(1, n):
        inflation[t] = 0.9 * inflation[t-1] + 0.1 * 2.0 + np.random.normal(0, 0.3)

    # 3. External Variables (Random walks / I(0) diffs)
    # REER Change (mean 0)
    reer_change = np.random.normal(0, 1.0, n)
    
    # Reserves Change (mean 0)
    reserves_change = np.random.normal(0, 10.0, n) # billions

    df = pd.DataFrame({
        "DATE": dates,
        "SHIBOR_3M": nominal,
        "CPI_YOY": inflation,
        "REER_CHANGE": reer_change,
        "RESERVES_CHANGE": reserves_change,
        "Real_Rate_Proxy": nominal - inflation # r_t = i_t - pi_t
    })
    
    return df

import glob

def load_reserves(raw_path):
    print("Parsing SAFE Reserves Data...")
    safe_dir = os.path.join(raw_path, "safe")
    
    all_data = []
    
    files = sorted(glob.glob(os.path.join(safe_dir, "safe_ora_*.xls*")))
    for f in files:
        if "~$" in f: continue 
        filename = os.path.basename(f)
        # Extract year roughly
        year_cand = "".join(filter(str.isdigit, filename))
        if len(year_cand) != 4: continue
        year = year_cand
        
        try:
            # Read header=None to scan
            df_raw = pd.read_excel(f, header=None)
            
            # Find row index 
            target_row = None
            for idx, row in df_raw.iterrows():
                val = str(row[0])
                if "Foreign currency reserves" in val or "外汇储备" in val:
                    target_row = idx
                    break
            
            if target_row is None:
                print(f"Warning: Could not find Foreign currency reserves in {filename}")
                continue
            
            print(f"Parsed {filename}: Row {target_row}")
                
            data_row = df_raw.iloc[target_row]
            
            # Columns: 1(Jan), 3(Feb), 5(Mar)... 23(Dec)
            months_data = []
            for m in range(12):
                col_idx = 1 + m*2
                if col_idx < len(data_row):
                    val = data_row.iloc[col_idx]
                    months_data.append(val)
                else:
                    months_data.append(np.nan)
            
            if year == "2017":
                print(f"2017 Data (Raw): {months_data}")
            
            # Create Series
            dates = pd.date_range(start=f"{year}-01-01", periods=12, freq="ME")
            ts = pd.Series(months_data, index=dates)
            all_data.append(ts)
            
        except Exception as e:
            print(f"Error parse {f}: {e}")

    if not all_data:
        return pd.Series()
        
    s_reserves = pd.concat(all_data).sort_index()
    
    # Clean strings: remove \xa0 and commas
    if s_reserves.dtype == object:
        s_reserves = s_reserves.astype(str).str.replace(r'[^\d.]', '', regex=True)
        
    s_reserves = pd.to_numeric(s_reserves, errors='coerce') * 0.1
    s_reserves.name = "Reserves"
    return s_reserves

def load_reer(raw_path):
    print("Parsing BIS REER Data...")
    bis_file = os.path.join(raw_path, "bis/reer_extracted/WS_EER_csv_col.csv")
    if not os.path.exists(bis_file):
        print("BIS file not found.")
        return pd.Series()
        
    try:
        df = pd.read_csv(bis_file)
        
        # Filter for China (Reference area = CN or China)
        # The column headers seem to contain metadata + Dates?
        # Actually in BIS "csv_col", the *time periods* are Rows usually? 
        # But earlier output showed "M,Monthly,R,Real..." as header row?
        # That implies series keys are in rows.
        # But wait, if keys are rows, where are the values?
        # Maybe values are in the columns?
        
        # Let's iterate rows and find the China one
        target_series = None
        
        # Searching for the row that contains "China" "Real" "Broad"
        # We assume the First few columns are description
        
        # We can detect by checking if "CN" or "China" is in the row string
        for idx, row in df.iterrows():
            row_str = str(row.values[:15]) # Check first 15 columns for metadata
            if ("China" in row_str or "'CN'" in row_str) and "Real" in row_str and "Broad" in row_str:
                # Found it
                target_series = row
                break
        
        if target_series is None:
            print("Warning: China REER row not found.")
            return pd.Series()
            
        # Extract Date columns
        # Columns that look like YYYY-MM
        vals = []
        dates = []
        
        for col in df.columns:
            # Check if col is YYYY-MM
            if len(col) == 7 and col[4] == '-' and col[:4].isdigit():
                 try:
                    dt = pd.to_datetime(col + "-01")
                    val = target_series[col]
                    dates.append(dt)
                    vals.append(val)
                 except:
                    pass
        
        if not dates:
            # Maybe date format differs? e.g. 1994M01?
            # Or data is in the remaining columns regardless of name?
            # Let's try parsing columns as dates if they match regex
            pass
            
        s_reer = pd.Series(vals, index=dates)
        s_reer = pd.to_numeric(s_reer, errors='coerce')
        s_reer = s_reer.sort_index()
        s_reer = s_reer.groupby(level=0).mean()
        s_reer.index = s_reer.index + pd.offsets.MonthEnd(0)
        
        return s_reer

    except Exception as e:
        print(f"Error parse REER: {e}")
        return pd.Series()

def load_real_data(config):
    print("Loading Real Data (SHIBOR/CPI/REER/Reserves)...")
    raw_path = config["paths"]["data_raw"]
    
    # 1. SHIBOR
    shibor_file = os.path.join(raw_path, "shibor_all.csv")
    if not os.path.exists(shibor_file):
        return generate_mock_data(config)
    df_shibor = pd.read_csv(shibor_file)
    df_shibor["DATE"] = pd.to_datetime(df_shibor["日期"])
    df_shibor["SHIBOR_3M"] = pd.to_numeric(df_shibor["3M-定价"], errors="coerce")
    df_shibor = df_shibor.set_index("DATE").sort_index()
    df_shibor_m = df_shibor["SHIBOR_3M"].resample("ME").mean()
    
    # 2. CPI
    cpi_file = os.path.join(raw_path, "cpi_yearly.csv")
    if not os.path.exists(cpi_file):
        return generate_mock_data(config)
    df_cpi = pd.read_csv(cpi_file)
    df_cpi["DATE"] = pd.to_datetime(df_cpi["日期"])
    df_cpi["CPI_YOY"] = pd.to_numeric(df_cpi["今值"], errors="coerce")
    df_cpi_m = df_cpi.set_index("DATE").sort_index()["CPI_YOY"].resample("ME").last()
    
    # 3. Reserves
    s_reserves = load_reserves(raw_path)
    # Change
    s_reserves_diff = s_reserves.diff()
    
    # 4. REER
    s_reer = load_reer(raw_path)
    # Log Change %
    s_reer_diff = np.log(s_reer).diff() * 100
    
    # 5. Merge
    df = pd.concat([df_shibor_m, df_cpi_m, s_reer_diff, s_reserves_diff], axis=1)
    df.columns = ["SHIBOR_3M", "CPI_YOY", "REER_CHANGE", "RESERVES_CHANGE"]
    
    start_date = config["data"]["start_date"]
    end_date = config["data"]["end_date"]
    df = df[(df.index >= start_date) & (df.index <= end_date)]
    
    # Fill missing
    if df["REER_CHANGE"].isna().sum() > 0:
        print(f"Warning: REER missing count: {df['REER_CHANGE'].isna().sum()}")
    if df["RESERVES_CHANGE"].isna().sum() > 0:
        print(f"Warning: Reserves missing count: {df['RESERVES_CHANGE'].isna().sum()}")
        
    df = df.fillna(0.0)
    
    df["Real_Rate_Proxy"] = df["SHIBOR_3M"] - df["CPI_YOY"]
    df = df.reset_index()
    return df

def main():
    config = load_config()
    raw_path = config["paths"]["data_raw"]
    processed_path = config["paths"]["data_processed"]
    
    os.makedirs(processed_path, exist_ok=True)
    
    try:
        df = load_real_data(config)
    except Exception as e:
        print(f"Error loading real data: {e}. Falling back to mock.")
        # Print stack trace
        import traceback
        traceback.print_exc()
        df = generate_mock_data(config)
    
    # Save
    out_file = os.path.join(processed_path, "dataset.csv")
    df.to_csv(out_file, index=False)
    print(f"Data saved to {out_file}")
    print(df.head())
    print(df.tail())

if __name__ == "__main__":
    main()
