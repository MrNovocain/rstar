
import numpy as np
import pandas as pd
from pathlib import Path
import os
import glob
import re

RAW_DIR = Path("data/raw")

def load_reserves_robust():
    safe_dir = RAW_DIR / "safe"
    all_series = []
    files = sorted(glob.glob(str(safe_dir / "safe_ora_*.xls*")))
    
    for f in files:
        if "~$" in f: continue
        try:
            df_raw = pd.read_excel(f, header=None)
            
            # Find target row (Foreign currency reserves)
            target_idx = None
            for idx, row in df_raw.iterrows():
                val = str(row[0])
                if "Foreign currency reserves" in val or "外汇储备" in val:
                    target_idx = idx; break
            
            if target_idx is None: continue
            
            # Find header row with dates (YYYY.MM)
            # Look at target_idx and up to 5 rows above
            header_idx = None
            date_cols = {}
            for h_idx in range(max(0, target_idx-5), target_idx):
                row = df_raw.iloc[h_idx]
                for col_idx, cell in enumerate(row):
                    cell_str = str(cell)
                    match = re.search(r'(\d{4})[./\-](\d{1,2})', cell_str)
                    if match:
                        year, month = match.groups()
                        date = pd.to_datetime(f"{year}-{month}-01") + pd.offsets.MonthEnd(0)
                        date_cols[col_idx] = date
                if date_cols:
                    header_idx = h_idx; break
            
            if not date_cols:
                # Fallback to old logic if no dates found in header
                filename = os.path.basename(f)
                year_cand = "".join(filter(str.isdigit, filename))
                if len(year_cand) == 4:
                    year = year_cand
                    data_row = df_raw.iloc[target_idx]
                    vals = []
                    dates = pd.date_range(start=f"{year}-01-01", periods=12, freq="ME")
                    for m in range(12):
                        col_idx = 1 + m*2
                        if col_idx < len(data_row): vals.append(data_row.iloc[col_idx])
                        else: vals.append(np.nan)
                    all_series.append(pd.Series(vals, index=dates))
                continue

            # Extract values using mapping
            data_row = df_raw.iloc[target_idx]
            vals, dates = [], []
            for col_idx, date in date_cols.items():
                if col_idx < len(data_row):
                    vals.append(data_row.iloc[col_idx])
                    dates.append(date)
            
            all_series.append(pd.Series(vals, index=dates))
                
        except Exception as e:
            print(f"Error in {os.path.basename(f)}: {e}")
            
    if not all_series: return pd.Series(name="Reserves")
    s = pd.concat(all_series).sort_index()
    # Handle duplicates if any
    s = s[~s.index.duplicated(keep='last')]
    # Clean
    s = s.astype(str).str.replace(r'[^\d.]', '', regex=True)
    s = pd.to_numeric(s, errors='coerce') * 0.1
    return s

if __name__ == "__main__":
    s = load_reserves_robust()
    print("--- Robust Extraction Results ---")
    print(f"Total entries: {len(s)}")
    print(f"NaNs: {s.isna().sum()}")
    print("\nRecent entries:")
    print(s.tail(10))
    
    print("\n2015 entries:")
    print(s["2015-01-01":"2015-12-31"])
    
    print("\nReserves Change (after filtering >= 2015-07):")
    df = pd.DataFrame({"Reserves": s})
    df["RESERVES_CHANGE"] = df["Reserves"].diff()
    df = df[df.index >= "2015-07-01"]
    print(df["RESERVES_CHANGE"].isna().sum(), "NaNs left in change.")
    print(df[df["RESERVES_CHANGE"].isna()])
