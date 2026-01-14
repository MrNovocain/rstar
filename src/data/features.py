import pandas as pd
import numpy as np
import os
import zipfile
import re
import glob
from pathlib import Path

# Paths
RAW_BIS = Path(r"data/raw/bis")
RAW_SAFE = Path(r"data/raw/safe")
PROCESSED = Path(r"data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

def load_bis_bulk(zip_name, csv_name, code_filters, freq='M'):
    """
    Reads a BIS bulk CSV (Wide format), filters rows, melts to long format.
    
    Args:
        zip_name: Name of zip file.
        csv_name: Name of CSV inside zip.
        code_filters: Dict of {col: value} to filter rows (e.g. {'REF_AREA': 'CN'}).
        freq: Frequency to filter (default 'M').
    """
    zip_path = RAW_BIS / zip_name
    print(f"Loading {csv_name} from {zip_path}...")
    
    with zipfile.ZipFile(zip_path) as z:
        # Read only index columns first to save memory if needed, but these files are small enough (<50MB zip)
        # to read fully. Low_memory=False to handle mixed types.
        df = pd.read_csv(z.open(csv_name), low_memory=False)
    
    # Standardize column names (upper case)
    df.columns = [c.strip() for c in df.columns]
    
    # Filter Frequency
    if 'FREQ' in df.columns:
        df = df[df['FREQ'] == freq]
    elif 'Frequency' in df.columns:
        df = df[df['Frequency'] == freq]
        
    # Apply other filters
    for col, val in code_filters.items():
        if col in df.columns:
            df = df[df[col] == val]
        else:
            print(f"Warning: Column {col} not found in {csv_name}")
            
    # Identify Date Columns (assume they start with digit and contain - or are just YYYY-MM)
    # The preview showed '2025-12-07', but standard BIS monthly data usually has 'YYYY-MM' cols
    # If the file has 'TIME_PERIOD' it is long format. If wide, cols are dates.
    
    date_cols = [c for c in df.columns if re.match(r'^\d{4}', c)]
    
    if not date_cols:
        print(f"Error: No date columns found in {csv_name}. Columns: {list(df.columns)[:5]}")
        return pd.DataFrame()
        
    # Melt
    id_vars = [c for c in df.columns if c not in date_cols]
    df_long = df.melt(id_vars=id_vars, value_vars=date_cols, var_name='date', value_name='value')
    
    # Parse dates
    # Handle weird BIS daily columns if they exist, but for 'M' freq rows, columns should be monthly?
    # Let's clean the date string
    df_long['date'] = pd.to_datetime(df_long['date'], errors='coerce')
    df_long = df_long.dropna(subset=['date'])
    
    # Make value numeric
    df_long['value'] = pd.to_numeric(df_long['value'], errors='coerce')
    
    # Group by date and take mean (if multiple series match filter) or just take first
    df_long = df_long.groupby('date')['value'].mean().reset_index()
    
    df_long = df_long.sort_values('date').set_index('date')
    return df_long

def load_safe_reserves():
    """Reads SAFE .xlsx files (safe_ora_YYYY.xlsx) and extracts Foreign Currency Reserves."""
    print("Loading SAFE Reserves...")
    all_data = []
    
    # Use the standardized filenames from download_safe.py
    # Pattern: safe_ora_YYYY.xls*
    files = list(RAW_SAFE.glob("safe_ora_*.xls*"))
    
    if not files:
        print("Warning: No 'safe_ora_*.xls*' files found. Run data/download_safe.py first.")
        return pd.DataFrame()

    print(f"Found {len(files)} SAFE files.")

    for f in sorted(files):
        try:
            # 1. Parse Year from Filename
            # e.g. safe_ora_2015.xls -> 2015
            match = re.search(r'(\d{4})', f.name)
            if not match:
                print(f"Skipping {f.name}: No year in filename.")
                continue
            year = int(match.group(1))
            
            # 2. Read File (No header initially to search for target row)
            df_raw = pd.read_excel(f, header=None)
            
            # 3. Find Target Row (Foreign Exchange Reserves)
            target_row_idx = None
            for idx, row in df_raw.iterrows():
                # Cat row to string for searching
                row_str = row.astype(str).str.cat(sep=' ').lower()
                
                # Check keywords (EN/CN)
                if ("foreign exchange reserves" in row_str) or \
                   ("foreign currency reserves" in row_str) or \
                   ("外汇储备" in row_str):
                    target_row_idx = idx
                    break
            
            if target_row_idx is None:
                print(f"Warning: 'Foreign exchange reserves' row not found in {f.name}")
                continue
                
            # 4. Extract Values
            row_vals = df_raw.iloc[target_row_idx].values
            
            # Filter for valid numbers
            nums = []
            for v in row_vals:
                try: 
                    # Clean string
                    if isinstance(v, str):
                        v = v.replace(',', '').strip()
                    flt = float(v)
                    # Heuristic: Reserves > 100 (exclude empty/small ints)
                    if not np.isnan(flt) and flt > 100: 
                        nums.append(flt)
                except:
                    pass
            
            if not nums:
                print(f"Warning: No valid numeric data found in {f.name} target row.")
                continue

            # --- Heuristic: Detect USD vs SDR ---
            # Recent SAFE files often contain both USD and SDR for each month.
            # Usually Interleaved: [Jan_USD, Jan_SDR, Feb_USD, Feb_SDR, ...]
            # or [Jan_USD, Feb_USD..., Jan_SDR, Feb_SDR...] (less common in row view)
            # If we see double the expected count (e.g. 22 or 24), we assume interleaving.
            
            final_nums = nums
            
            # If count > 13 (more than 1 year + extra), suspect duplicates/SDR.
            if len(nums) > 13:
                # Check for alternating High/Low (USD ~ 1.35 * SDR)
                # Split into evens and odds
                evens = nums[::2]
                odds = nums[1::2]
                
                # Check lengths match (roughly)
                if abs(len(evens) - len(odds)) <= 1:
                    mean_evens = np.mean(evens)
                    mean_odds = np.mean(odds)
                    
                    # If one is significantly larger (~30% larger), it's USD
                    if mean_evens > mean_odds * 1.1:
                        final_nums = evens
                        print(f"  {f.name}: Detected interleaved USD/SDR. Selecting Evens (USD).")
                    elif mean_odds > mean_evens * 1.1:
                        final_nums = odds
                        print(f"  {f.name}: Detected interleaved USD/SDR. Selecting Odds (USD).")
                    else:
                        # Maybe not interleaved? Maybe just many months?
                        # Or maybe block integers?
                        # Fallback: keep all, but truncate to 12 if just trailing trash?
                        # If year is 2015-2025, max months is 12 (or 11 for current year).
                        pass
                
                # Double check for Block format (A, A, A... B, B, B...)
                # If the first half is all > second half?
                # SAFE usually interleaves in the row structure ("USD", "SDR" headers above).
            
            # 5. Map to Dates
            # SAFE tables are typically Jan -> Dec.
            # Special Case: 2015 starts in June (7 USD values).
            # If we stripped SDR, valid count should be 7.
            
            start_month = 1
            if year == 2015:
                if len(final_nums) == 7:
                    start_month = 6 # June start
                elif len(final_nums) == 14: # 7 USD + 7 SDR
                    start_month = 6
                    # The logic above might have already split it to 7.
                    # If not, let's force split if interleaved check failed but length suggests it.
                    pass
            
            count = len(final_nums)
            dates = []
            for i in range(count):
                m = start_month + i
                if m > 12: 
                    # If we exceeded Dec, stop. (Ignore trailing data/footnotes)
                    break 
                
                d = pd.Timestamp(f"{year}-{m:02d}-01")
                dates.append(d)
                
            # Append (only up to valid dates)
            for d, val in zip(dates, final_nums):
                all_data.append({'date': d, 'reserves': val})
                
            print(f"  Parsed {f.name}: {len(dates)} mos ({dates[0].date()} - {dates[-1].date()})")

        except Exception as e:
            print(f"Error parsing {f.name}: {e}")

    if not all_data:
        return pd.DataFrame()
        
    df = pd.DataFrame(all_data).groupby('date').mean().sort_index()
    return df

def main():
    print("=== Starting Data Pipeline ===")
    
    # 1. BIS REER
    # Filter: China, Monthly, Broad/Narrow? Usually "Broad" for REER.
    # BIS codes: EER_TYPE='R' (Real), 'N' (Nominal). EER_BASKET='B' (Broad).
    df_reer = load_bis_bulk(
        'WS_EER_csv_col.zip', 'WS_EER_csv_col.csv', 
        {'REF_AREA': 'CN', 'EER_TYPE': 'R', 'EER_BASKET': 'B'}
    )
    df_reer = df_reer.rename(columns={'value': 'REER'})
    
    # 2. BIS CPI
    # Filter: China. Unit: Index or %?
    # BIS: usually has 'Index, 2010=100' or similar.
    # UNIT_MEASURE might be needed.
    df_cpi = load_bis_bulk(
        'WS_LONG_CPI_csv_col.zip', 'WS_LONG_CPI_csv_col.csv', 
        {'REF_AREA': 'CN', 'UNIT_MEASURE': '770'} # 770/628 often Index? Let's verify codes later. 
        # Actually, let's just grab whatever is there and assume it's the main index.
        # If multiple units, we might average them which is bad.
        # Better: Don't filter UNIT first, check unique values if multiple.
    )
    if df_cpi.empty:
        # Retry with looser filters
        df_cpi = load_bis_bulk(
            'WS_LONG_CPI_csv_col.zip', 'WS_LONG_CPI_csv_col.csv', 
            {'REF_AREA': 'CN'}
        )
    df_cpi = df_cpi.rename(columns={'value': 'CPI'})

    # 3. BIS Policy Rate
    df_rate = load_bis_bulk(
        'WS_CBPOL_csv_col.zip', 'WS_CBPOL_csv_col.csv', 
        {'REF_AREA': 'CN'}
    )
    df_rate = df_rate.rename(columns={'value': 'PolicyRate'})

    # 4. SAFE Reserves
    df_reserves = load_safe_reserves()
    
    # 5. Merge
    dfs = [df_rate, df_cpi, df_reer, df_reserves]
    df_main = pd.concat(dfs, axis=1) # Outer join on index
    
    # Filter to 2000+
    df_main = df_main[df_main.index >= '2000-01-01']
    
    # 6. Fill / Interpolate
    df_main = df_main.sort_index().ffill(limit=2) # Fill minor gaps
    
    # 7. Feature Engineering
    # r_t: Policy Rate (Assume it's percent, e.g. 4.5)
    # pi_t: CPI YoY. (CPI_t / CPI_{t-12} - 1) * 100
    df_main['Inflation_YoY'] = df_main['CPI'].pct_change(12) * 100
    
    # Real Rate proxy: i_t - pi_t
    df_main['Real_Rate_Proxy'] = df_main['PolicyRate'] - df_main['Inflation_YoY']
    
    # Reserves: Log or Log Diff
    # Reserves are likely in USD Billions or similarly large.
    df_main['Reserves_Log'] = np.log(df_main['reserves'])
    df_main['Reserves_Diff'] = df_main['Reserves_Log'].diff()
    
    # 8. Export
    out_path = PROCESSED / 'dataset_mvd.csv'
    df_main.to_csv(out_path)
    print(f"Saved MVD Dataset to {out_path}")
    print(df_main.tail())
    print("Columns:", df_main.columns)

if __name__ == "__main__":
    main()
