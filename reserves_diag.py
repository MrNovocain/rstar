
import numpy as np
import pandas as pd
from pathlib import Path
import os
import glob

RAW_DIR = Path("data/raw")

def load_reserves():
    safe_dir = RAW_DIR / "safe"
    all_data = []
    files = sorted(glob.glob(str(safe_dir / "safe_ora_*.xls*")))
    
    extraction_log = []
    
    for f in files:
        if "~$" in f: continue
        try:
            filename = os.path.basename(f)
            year_cand = "".join(filter(str.isdigit, filename))
            if len(year_cand) != 4: continue
            year = year_cand
            
            df_raw = pd.read_excel(f, header=None)
            target_row = None
            for idx, row in df_raw.iterrows():
                val = str(row[0])
                if "Foreign currency reserves" in val or "外汇储备" in val:
                    target_row = idx; break
            
            if target_row is not None:
                data_row = df_raw.iloc[target_row]
                vals = []
                for m in range(12):
                    col_idx = 1 + m*2
                    if col_idx < len(data_row):
                        v = data_row.iloc[col_idx]
                        vals.append(v)
                    else:
                        vals.append(np.nan)
                
                dates = pd.date_range(start=f"{year}-01-01", periods=12, freq="ME")
                ser = pd.Series(vals, index=dates)
                all_data.append(ser)
                extraction_log.append(f"File {filename}: Extracted {ser.notna().sum()}/12 months")
            else:
                extraction_log.append(f"File {filename}: Target row NOT FOUND")
        except Exception as e:
            extraction_log.append(f"File {os.path.basename(f)}: Error - {str(e)}")
        
    if not all_data: return pd.Series(name="Reserves"), extraction_log
    s = pd.concat(all_data).sort_index()
    s = s.astype(str).str.replace(r'[^\d.]', '', regex=True)
    s = pd.to_numeric(s, errors='coerce') * 0.1
    return s, extraction_log

if __name__ == "__main__":
    reserves, log = load_reserves()
    
    with open("reserves_diag.txt", "w", encoding="utf-8") as f:
        f.write("--- Extraction Log ---\n")
        for line in log:
            f.write(line + "\n")
        
        f.write("\n--- Reserves Series (Raw after extraction) ---\n")
        f.write(str(reserves) + "\n")
        
        f.write("\n--- NaNs in Reserves (after 2015-07) ---\n")
        r_filtered = reserves[reserves.index >= "2015-07-01"]
        f.write(str(r_filtered[r_filtered.isna()]) + "\n")
        
        f.write("\n--- Reserves Change (Diff) ---\n")
        diff = reserves.diff()
        diff_filtered = diff[diff.index >= "2015-07-01"]
        f.write(str(diff_filtered[diff_filtered.isna()]) + "\n")

    print("Diagnostic written to reserves_diag.txt")
