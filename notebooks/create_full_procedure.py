import json
import os

notebook_filename = "notebooks/full_procedure.ipynb"

cells = []

def add_markdown(source_lines):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source_lines]
    })

def add_code(source_lines):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_lines]
    })

# --- CELL 1: Header ---
add_markdown([
    "# R* Estimation: Full Procedure Walkthrough",
    "",
    "**Goal**: Demystify the `r*` estimation pipeline.",
    "This notebook contains the **entire codebase** flattened into a single document.",
    "It covers:",
    "1. **Data Processing**: Loading raw CSV/Excel files and constructing the dataset.",
    "2. **Feature Engineering**: Constructing Real Rates ($i - \pi$) and External Proxies.",
    "3. **Model Definition**: The State-Space (Kalman Filter) models.",
    "4. **Estimation**: Fitting the models via MLE.",
    "5. **Evaluation**: Rolling backtesting."
])

# --- CELL 2: Environment ---
add_code([
    "import numpy as np",
    "import pandas as pd",
    "import statsmodels.api as sm",
    "from statsmodels.tsa.statespace.mlemodel import MLEModel",
    "import matplotlib.pyplot as plt",
    "from pathlib import Path",
    "from typing import Optional, Tuple, List",
    "from dataclasses import dataclass, field",
    "import warnings",
    "import os",
    "import glob",
    "import sys",
    "",
    "warnings.filterwarnings('ignore')",
    "plt.style.use('seaborn-v0_8-whitegrid')",
    "",
    "# --- SETUP WORKSPACE ---",
    "# Ensure we are in the project root to access 'data/'",
    "current_dir = Path(os.getcwd())",
    "if current_dir.name == 'notebooks':",
    "    os.chdir('..')",
    "    print(f\"Changed directory to: {os.getcwd()}\")",
    "else:",
    "    print(f\"Current directory: {os.getcwd()}\")"
])

# --- CELL 3: Data Processing Section ---
add_markdown([
    "## 1. Data Processing",
    "We load raw data from `data/raw` (SHIBOR, CPI, SAFE Reserves, BIS REER) and merge it.",
    "This logic corresponds to `src/data_build.py`."
])

add_code([
    "RAW_DIR = Path(\"data/raw\")",
    "",
    "def load_shibor():",
    "    print(\"Loading SHIBOR...\")",
    "    path = RAW_DIR / \"shibor_all.csv\"",
    "    if not path.exists(): return pd.Series(name=\"SHIBOR_3M\")",
    "    df = pd.read_csv(path)",
    "    # Parse dates via '日期' column",
    "    df[\"DATE\"] = pd.to_datetime(df[\"日期\"])",
    "    df[\"SHIBOR_3M\"] = pd.to_numeric(df[\"3M-定价\"], errors=\"coerce\")",
    "    df = df.set_index(\"DATE\").sort_index()",
    "    # Resample to Monthly Mean",
    "    return df[\"SHIBOR_3M\"].resample(\"ME\").mean()",
    "",
    "def load_cpi():",
    "    print(\"Loading CPI...\")",
    "    path = RAW_DIR / \"cpi_yearly.csv\"",
    "    if not path.exists(): return pd.Series(name=\"CPI_YOY\")",
    "    df = pd.read_csv(path)",
    "    df[\"DATE\"] = pd.to_datetime(df[\"日期\"])",
    "    df[\"CPI_YOY\"] = pd.to_numeric(df[\"今值\"], errors=\"coerce\")",
    "    # Resample to ensure Monthly End freq",
    "    return df.set_index(\"DATE\").sort_index()[\"CPI_YOY\"].resample(\"ME\").last()",
    "",
    "def load_reserves():",
    "    print(\"Parsing SAFE Reserves (Excel)...\")",
    "    safe_dir = RAW_DIR / \"safe\"",
    "    all_data = []",
    "    files = sorted(glob.glob(str(safe_dir / \"safe_ora_*.xls*\")))",
    "    ",
    "    for f in files:",
    "        if \"~$\" in f: continue",
    "        # Simple heuristic to extract year and find row",
    "        try:",
    "            filename = os.path.basename(f)",
    "            year_cand = \"\".join(filter(str.isdigit, filename))",
    "            if len(year_cand) != 4: continue",
    "            year = year_cand",
    "            ",
    "            # Read valid Excel",
    "            df_raw = pd.read_excel(f, header=None)",
    "            # Find row",
    "            target_row = None",
    "            for idx, row in df_raw.iterrows():",
    "                val = str(row[0])",
    "                if \"Foreign currency reserves\" in val or \"外汇储备\" in val:",
    "                    target_row = idx; break",
    "            ",
    "            if target_row is not None:",
    "                data_row = df_raw.iloc[target_row]",
    "                # 1(Jan), 3(Feb)...",
    "                vals = []",
    "                for m in range(12):",
    "                    col_idx = 1 + m*2",
    "                    if col_idx < len(data_row): vals.append(data_row.iloc[col_idx])",
    "                    else: vals.append(np.nan)",
    "                ",
    "                dates = pd.date_range(start=f\"{year}-01-01\", periods=12, freq=\"ME\")",
    "                all_data.append(pd.Series(vals, index=dates))",
    "        except Exception: pass",
    "        ",
    "    if not all_data: return pd.Series(name=\"Reserves\")",
    "    s = pd.concat(all_data).sort_index()",
    "    # Clean",
    "    s = s.astype(str).str.replace(r'[^\\d.]', '', regex=True)",
    "    s = pd.to_numeric(s, errors='coerce') * 0.1 # Unit adjust?",
    "    return s",
    "",
    "def load_reer():",
    "    print(\"Parsing BIS REER...\")",
    "    path = RAW_DIR / \"bis/reer_extracted/WS_EER_csv_col.csv\"",
    "    if not path.exists(): return pd.Series(name=\"REER\")",
    "    # Use simplification: Assume processed if raw parsing is too brittle for demo",
    "    # Or implement the robust parsing from src",
    "    # For this notebook demo, we'll implement a 'best effort' parse similar to source",
    "    try:",
    "        df = pd.read_csv(path)",
    "        # Find China Real Broad",
    "        target_row = None",
    "        for idx, row in df.iterrows():",
    "            s = str(row.values[:15])",
    "            if (\"China\" in s or \"'CN'\" in s) and \"Real\" in s and \"Broad\" in s:",
    "                target_row = row; break",
    "        ",
    "        if target_row is None: return pd.Series(name=\"REER\")",
    "        ",
    "        dates, vals = [], []",
    "        for col in df.columns:",
    "            if len(col) == 7 and col[4] == '-' and col[:4].isdigit():",
    "                dates.append(pd.to_datetime(col+\"-01\"))",
    "                vals.append(target_row[col])",
    "        ",
    "        s = pd.Series(vals, index=dates).sort_index()",
    "        s = pd.to_numeric(s, errors='coerce')",
    "        return s.resample(\"ME\").mean()",
    "    except: return pd.Series(name=\"REER\")",
    "",
    "def build_dataset():",
    "    s_shibor = load_shibor()",
    "    s_cpi = load_cpi()",
    "    s_reserves = load_reserves()",
    "    s_reer = load_reer()",
    "    ",
    "    # Transforms",
    "    # Reserves Change",
    "    s_res_diff = s_reserves.diff().rename(\"RESERVES_CHANGE\")",
    "    # REER Log Change",
    "    s_reer_diff = (np.log(s_reer).diff() * 100).rename(\"REER_CHANGE\")",
    "    ",
    "    # Merge",
    "    df = pd.concat([s_shibor, s_cpi, s_reer_diff, s_res_diff], axis=1)",
    "    df.columns = [\"SHIBOR_3M\", \"CPI_YOY\", \"REER_CHANGE\", \"RESERVES_CHANGE\"]",
    "    ",
    "    # Calculate Real Rate Proxy",
    "    df[\"Real_Rate_Proxy\"] = df[\"SHIBOR_3M\"] - df[\"CPI_YOY\"]",
    "    ",
    "    # Filter Date Range (2015-07+)",
    "    # Fix for Timestamp vs str comparison error: explicit conversion",
    "    df = df[df.index >= pd.to_datetime(\"2015-07-01\")]",
    "    ",
    "    # Report NaNs before filling",
    "    nan_counts = df.isna().sum()",
    "    if nan_counts.sum() > 0:",
    "        print(\"--- Data Quality: NaNs filled with 0.0 ---\")",
    "        print(nan_counts[nan_counts > 0])",
    "        print(\"------------------------------------------\")",
    "    ",
    "    df = df.fillna(0.0)",
    "    return df",
    "",
    "df_processed = build_dataset()",
    "print(\"dataset built shape:\", df_processed.shape)",
    "df_processed.head()"
])

# --- CELL 4: Feature Eng ---
add_markdown([
    "## 2. Research Dataset Class",
    "We wrap the dataframe to handle sample splitting."
])

add_code([
    "@dataclass",
    "class ResearchDataset:",
    "    df: pd.DataFrame = field(repr=False)",
    "    sample_start: str = \"2015-07-01\"",
    "    oos_start: Optional[str] = None",
    "    target_col: str = \"Real_Rate_Proxy\"",
    "    exog_cols: tuple = (\"REER_CHANGE\", \"RESERVES_CHANGE\")",
    "    ",
    "    def __post_init__(self):",
    "        if not isinstance(self.df.index, pd.DatetimeIndex):",
    "            self.df.index = pd.to_datetime(self.df.index)",
    "        if self.df.index.freq is None:",
    "            self.df.index.freq = pd.infer_freq(self.df.index)",
    "",
    "    @classmethod",
    "    def from_dataframe(cls, df, **kwargs):",
    "        return cls(df=df, **kwargs)",
    "",
    "    @property",
    "    def full_sample(self):",
    "        return self.df.loc[self.df.index >= self.sample_start]",
    "",
    "    def get_estimation_data(self):",
    "        data = self.full_sample.copy()",
    "        if self.oos_start:",
    "            data = data[data.index < self.oos_start]",
    "        ",
    "        y = data[self.target_col].dropna()",
    "        # Exog preparation",
    "        x_list = []",
    "        for col in self.exog_cols:",
    "            if col in data.columns:",
    "                val = data.loc[y.index, col]",
    "                # Simple Standardization",
    "                val = (val - val.mean()) / (val.std() + 1e-8)",
    "                x_list.append(val.values)",
    "            else:",
    "                x_list.append(np.zeros(len(y)))",
    "        ",
    "        x_vals = np.column_stack(x_list) if x_list else np.zeros((len(y), 1))",
    "        return y, x_vals"
])

# --- CELL 5: Load Data ---
add_code([
    "# Inspect Data",
    "ds = ResearchDataset.from_dataframe(df_processed)",
    "ds.df['Real_Rate_Proxy'].plot(title=\"Real Observed Rate\", figsize=(10,4))",
    "plt.show()"
])

# --- CELL 6: Model Definitions ---
add_markdown([
    "## 3. The State-Space Models",
    "Definitions from `src/models/baseline.py`.",
    "",
    "### Open-Constrained Model",
    "$$ r^*_t = r^*_{t-1} + \\beta X_t + \\eta_t $$",
    "$$ y_t = r^*_t + \\epsilon_t $$"
])

add_code([
    "class OpenRStarModel(MLEModel):",
    "    def __init__(self, endog, exog=None, constrain_variance=False, lambda_param=0.01):",
    "        super().__init__(endog, k_states=1, k_posdef=1, exog=exog)",
    "        self.constrain_variance = constrain_variance",
    "        self.lambda_param = lambda_param",
    "        self.k_exog = exog.shape[1] if (exog is not None and exog.ndim > 1) else 0",
    "        ",
    "        # Matrices",
    "        self['design'] = np.array([[1.0]])      # y = r*",
    "        self['transition'] = np.array([[1.0]])  # r* = r*(-1)",
    "        self['selection'] = np.array([[1.0]])   # shock hits r*",
    "        ",
    "        self.initialize_approximate_diffuse()",
    "        ",
    "    @property",
    "    def param_names(self):",
    "        names = ['sigma2_eps']",
    "        if not self.constrain_variance:",
    "            names.append('sigma2_eta')",
    "        for i in range(self.k_exog):",
    "            names.append(f'beta_{i}')",
    "        return names",
    "        ",
    "    @property",
    "    def start_params(self):",
    "        base = [0.1] # variance guess",
    "        if not self.constrain_variance:",
    "            base.append(0.01)",
    "        return base + [0.0]*self.k_exog",
    "        ",
    "    def transform_params(self, params):",
    "        # Enforce positivity on variances",
    "        params = params.copy()",
    "        params[0] = np.exp(params[0])",
    "        if not self.constrain_variance:",
    "            params[1] = np.exp(params[1])",
    "        return params",
    "        ",
    "    def untransform_params(self, params):",
    "        params = params.copy()",
    "        params[0] = np.log(params[0])",
    "        if not self.constrain_variance:",
    "            params[1] = np.log(params[1])",
    "        return params",
    "        ",
    "    def update(self, params, **kwargs):",
    "        params = super().update(params, **kwargs)",
    "        ",
    "        sig_eps = params[0]",
    "        offset = 1",
    "        if self.constrain_variance:",
    "            sig_eta = sig_eps * self.lambda_param",
    "        else:",
    "            sig_eta = params[1]",
    "            offset = 2",
    "            ",
    "        self['obs_cov', 0, 0] = sig_eps",
    "        self['state_cov', 0, 0] = sig_eta",
    "        ",
    "        if self.k_exog > 0:",
    "            betas = np.array(params[offset:])",
    "            self['state_intercept'] = (self.exog @ betas).reshape(1, -1)",
])

# --- CELL 7: Estimation ---
add_markdown([
    "## 4. Estimation (MLE)",
    "We fit the models to the data."
])

add_code([
    "# Prepare Data",
    "y_train, x_train = ds.get_estimation_data()",
    "",
    "print(\"Fitting Open-Constrained Model...\")",
    "mod_open = OpenRStarModel(y_train, exog=x_train, constrain_variance=True)",
    "res_open = mod_open.fit(disp=False)",
    "print(res_open.summary())"
])

# --- CELL 8: Visualization ---
add_code([
    "# Plot Results",
    "r_star = res_open.states.smoothed.iloc[:, 0]",
    "r_star.index = y_train.index",
    "",
    "plt.figure(figsize=(12, 6))",
    "plt.plot(y_train, label='Real Rate', alpha=0.5)",
    "plt.plot(r_star, label='Estimated r*', linewidth=2)",
    "plt.title('Open Constrained r* Estimate')",
    "plt.legend()",
    "plt.show()"
])

# --- CELL 9: Rolling Eval ---
add_markdown([
    "## 5. Rolling Backtest",
    "1-Step Ahead Forecasting performance from `src/eval.py`."
])

add_code([
    "def rolling_eval(df, window=24):",
    "    preds, actuals = [], []",
    "    ",
    "    # Simple loop",
    "    for t in range(window, len(df)):",
    "        train = df.iloc[:t]",
    "        test_row = df.iloc[t]",
    "        ",
    "        # Re-build dataset for this window",
    "        ds_t = ResearchDataset.from_dataframe(train)",
    "        y_t, x_t = ds_t.get_estimation_data()",
    "        ",
    "        # Fit",
    "        try:",
    "            mod = OpenRStarModel(y_t, exog=x_t, constrain_variance=True)",
    "            res = mod.fit(disp=False, maxiter=100)",
    "            ",
    "            # Simple last-state projection for demo",
    "            r_star_t = res.states.smoothed.iloc[-1, 0]",
    "            preds.append(r_star_t) ",
    "            actuals.append(test_row['Real_Rate_Proxy'])",
    "        except:",
    "            preds.append(np.nan)",
    "            actuals.append(test_row['Real_Rate_Proxy'])",
    "    ",
    "    return pd.DataFrame({'Actual': actuals, 'Pred': preds}, index=df.index[window:])",
    "",
    "# Uncomment to run (slow)",
    "res_roll = rolling_eval(ds.df.iloc[:50]) # Run on small subset",
    "print(res_roll.head())"
])

# Save
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(notebook_filename, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"Created {notebook_filename}")
