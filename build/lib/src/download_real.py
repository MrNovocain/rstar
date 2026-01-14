import akshare as ak
import pandas as pd
import os
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def download_shibor():
    print("Downloading SHIBOR data...")
    # macro_china_shibor_all() returns daily data for all tenors
    # It might be large.
    try:
        df = ak.macro_china_shibor_all()
        # Save raw first
        out_path = RAW_DIR / "shibor_all.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved SHIBOR to {out_path}")
        print("Columns:", df.columns.tolist())
        print(df.tail())
    except Exception as e:
        print(f"Error downloading SHIBOR: {e}")

def download_cpi():
    print("Downloading CPI data...")
    try:
        # monthly (headline?)
        df = ak.macro_china_cpi_monthly()
        out_path = RAW_DIR / "cpi_monthly.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved CPI to {out_path}")
        print("Columns:", df.columns.tolist())
        print(df.tail())
    except Exception as e:
        print(f"Error downloading CPI: {e}")

def download_cpi_yearly():
    print("Downloading CPI Yearly (YoY) data...")
    try:
        df = ak.macro_china_cpi_yearly()
        out_path = RAW_DIR / "cpi_yearly.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved CPI Yearly to {out_path}")
        print("Columns:", df.columns.tolist())
        print(df.tail())
    except Exception as e:
        print(f"Error downloading CPI Yearly: {e}")

def download_reserves():
    print("Downloading FX Reserves data...")
    try:
        # macro_china_fx_gold matches discovery
        df = ak.macro_china_fx_gold()
        out_path = RAW_DIR / "reserves.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved Reserves to {out_path}")
        print("Columns:", df.columns.tolist())
        print(df.tail())
    except Exception as e:
        print(f"Error downloading Reserves: {e}")

def download_reer():
    print("Attempting to download REER (BIS)...")
    try:
        # Try known function name from web even if dir() didn't show it (dynamic import?)
        if hasattr(ak, "macro_china_bis_reer"):
            df = ak.macro_china_bis_reer()
        else:
            # Fallback attempts
            print("macro_china_bis_reer not in ak dir. Trying submodules?")
            # Actually, let's try accessing it if it's there
            # Assuming it fails.
            print("Skipping REER: Function not found.")
            return

        out_path = RAW_DIR / "reer.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved REER to {out_path}")
    except Exception as e:
        print(f"Error downloading REER: {e}")

if __name__ == "__main__":
    download_shibor()
    download_cpi()
    download_cpi_yearly()
    download_reserves()
    download_reer()
