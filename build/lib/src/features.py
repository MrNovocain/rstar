"""
features.py

Responsibility:
1. Load data/processed/dataset.csv.
2. Construct r_t (Real Rate) = i_t - pi_t.
3. Construct x_t (External factors).
4. Return ready-to-model DataFrames for statsmodels.
"""

import pandas as pd
import yaml
import os

def load_config():
    # Helper to find config from src/ or root
    if os.path.exists("config.yaml"):
        return yaml.safe_load(open("config.yaml"))
    elif os.path.exists("../config.yaml"):
        return yaml.safe_load(open("../config.yaml"))
    else:
        raise FileNotFoundError("config.yaml not found")

def load_data():
    config = load_config()
    processed_path = config["paths"]["data_processed"]
    file_path = os.path.join(processed_path, "dataset.csv")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found. Run 'make data' first.")
    
    df = pd.read_csv(file_path, parse_dates=["DATE"], index_col="DATE")
    return df, config

def get_features():
    """
    Returns:
        endog (pd.Series): r_t (Real Rate)
        exog (pd.DataFrame): x_t (External proxies)
    """
    df, config = load_data()
    
    # 1. Construct r_t
    nom_col = config["variables"]["nominal_rate"]
    inf_col = config["variables"]["inflation"]
    
    # r_t = i_t - pi_t
    # Note: Ensure units are consistent. 
    # Usually both are in percent (e.g., 2.0 for 2%). difference is fine.
    r_t = df[nom_col] - df[inf_col]
    r_t.name = "real_rate"
    
    # 2. Construct x_t
    ext_cols = config["variables"]["external"]
    x_t = df[ext_cols].copy()
    
    # Standardize x_t? 
    # For Kalman filter convergence, it's often good to conform scale.
    # We'll leave raw for now as per minimal model, but keeping in mind.
    
    return r_t, x_t

if __name__ == "__main__":
    r, x = get_features()
    print("Features constructed.")
    print("r_t head:\n", r.head())
    print("x_t head:\n", x.head())
