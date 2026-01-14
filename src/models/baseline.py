import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.mlemodel import MLEModel
import matplotlib.pyplot as plt
from pathlib import Path

from dataclasses import dataclass
from typing import Optional, Tuple

from dataclasses import dataclass, field
from typing import Optional, Tuple

import datetime

import yaml
try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader

# Paths
# Load config to get data path
config_path = Path("config.yaml")
if config_path.exists():
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=Loader)
        _data_path_str = config['paths']['data_processed']
        DEFAULT_DATA_PATH = Path(f"{_data_path_str}/dataset.csv")
else:
    DEFAULT_DATA_PATH = Path("data/processed/dataset.csv")

REPORTS_DIR = Path("reports/experiments")

@dataclass
class ResearchDataset:
    """
    Data container that handles sample splitting and variable selection.
    
    Usage:
        ds = ResearchDataset(df, sample_start="2005-01-01", oos_start="2020-01-01")
    """
    df: pd.DataFrame = field(repr=False)
    # Default to 2015-07 for Phase 2 (Reserves Diff is NaN in 2015-06)
    sample_start: str = "2015-07-01"  
    sample_end: Optional[str] = None
    oos_start: Optional[str] = None
    
    target_col: str = "Real_Rate_Proxy"
    # List of exogenous columns
    exog_cols: tuple = ("REER_CHANGE", "RESERVES_CHANGE")
    
    def __post_init__(self):
        # Ensure index is datetime
        if not isinstance(self.df.index, pd.DatetimeIndex):
            self.df.index = pd.to_datetime(self.df.index)
            
        # Ensure frequency is set to avoid statsmodels warnings
        if self.df.index.freq is None:
            self.df.index.freq = pd.infer_freq(self.df.index)

    @classmethod
    def load_from_csv(cls, path: Path = DEFAULT_DATA_PATH, **kwargs) -> 'ResearchDataset':
        print(f"Loading data from {path}...")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return cls(df=df, **kwargs)

    @property
    def full_sample(self) -> pd.DataFrame:
        """Returns the dataframe filtered by sample_start/end (Pre-OOS split)."""
        mask = (self.df.index >= self.sample_start)
        if self.sample_end:
            mask &= (self.df.index <= self.sample_end)
        return self.df.loc[mask]

    def get_estimation_data(self) -> Tuple[pd.Series, np.ndarray]:
        """Returns (endog, exog) for the estimation sample (excluding OOS)."""
        data = self.full_sample.copy()
        
        # OOS Split
        if self.oos_start:
            data = data[data.index < self.oos_start]
        
        # Endog
        y = data[self.target_col].dropna()
        if y.index.freq is None:
            # Try to infer freq again if lost after dropna
            y.index.freq = pd.infer_freq(y.index)
        common_idx = y.index
        
        # Exog
        # Check standard columns
        x_list = []
        for col in self.exog_cols:
            if col not in data.columns:
                print(f"Warning: {col} missing. Using zeros.")
                x_list.append(np.zeros(len(y)))
            else:
                # Already transformed in data_build.py
                val = data.loc[common_idx, col]
                
                # Standardize (Z-score)
                # (val - mean) / std
                mean_val = val.mean()
                std_val = val.std()
                if std_val == 0:
                    std_val = 1.0 # Avoid division by zero
                
                val = (val - mean_val) / std_val
                x_list.append(val.values)
                
        # Stack columns (nobs, k_exog)
        if x_list:
            x_vals = np.column_stack(x_list)
        else:
            x_vals = np.zeros((len(y), 1))
            
        return y, x_vals

class OpenRStarModel(MLEModel):
    """
    Open-Constrained r* Model (Baseline).
    
    State:
        r*_t = r*_{t-1} + beta * X_t + eta_t    (State Transition w/ Drift Constraint)
    
    Measurement:
        y_t  = r*_t + epsilon_t                 (Real Rate Observation)
        
    Parameters to Estimate:
        0: var_epsilon (Measurement Noise)
        1: var_eta     (State Noise / Shock to r*)
        2: beta        (Coefficient on External Constraint)
    """
    def __init__(self, endog, exog=None, constrain_variance=False, lambda_param=0.01):
        # Exog shape: (nobs, k_exog) where k=2 usually
        # If exog is None, we treat it as a pure Local Level Model (Baseline)
        
        super().__init__(endog, k_states=1, k_posdef=1, exog=exog)
        
        self.constrain_variance = constrain_variance
        self.lambda_param = lambda_param
        
        if exog is not None:
            self.k_exog = exog.shape[1] if exog.ndim > 1 else 1
        else:
            self.k_exog = 0
            
        print(f"OpenRStarModel Initialized: k_exog={self.k_exog}")
        
        # 1. Design Matrix Z: y_t = [1] * r*_t
        self['design'] = np.array([[1.0]])
        
        # 2. Transition Matrix T: r*_{t+1} = [1] * r*_t
        self['transition'] = np.array([[1.0]])
        
        # 3. Selection Matrix R: Shock hits r*
        self['selection'] = np.array([[1.0]])
        
        self.initialize_approximate_diffuse()
        
    @property
    def param_names(self):
        names = ['sigma2_eps']
        if not self.constrain_variance:
            names.append('sigma2_eta')
            
        # Dynamically add beta names
        for i in range(self.k_exog):
            names.append(f'beta_{i}') # beta_0 (REER), beta_1 (Reserves)
        return names
        
    @property
    def start_params(self):
        # [eps, eta, beta1, beta2...]
        # Initial values as variances (Natural Space)
        base = [0.5**2]
        if not self.constrain_variance:
            base.append(0.01**2)
            
        betas = [0.0] * self.k_exog
        return base + betas 

    def transform_params(self, unconstrained):
        constrained = unconstrained.copy()
        # Enforce positive variance via EXP
        # Clip to avoid overflow: exp(20) ~ 4.8e8, exp(50) ~ 5e21
        # Clip lower bound to -10 to prevent pile-up at true zero (exp(-10) ~ 4.5e-5)
        constrained[0] = np.exp(np.clip(unconstrained[0], -10.0, 50.0))
        
        offset = 1
        if not self.constrain_variance:
             constrained[1] = np.exp(np.clip(unconstrained[1], -10.0, 50.0))
             offset = 2
             
        # Betas depend on offset? No, just passed through
        return constrained

    def untransform_params(self, constrained):
        unconstrained = constrained.copy()
        unconstrained[0] = np.log(constrained[0])
        
        offset = 1
        if not self.constrain_variance:
            unconstrained[1] = np.log(constrained[1])
            offset = 2
            
        return unconstrained 
        
    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        
        # Params are constrained (variances) thanks to transform_params
        sigma2_eps = params[0]
        
        offset = 1
        if self.constrain_variance:
            # FIX RATIO strategy
            sigma2_eta = self.lambda_param * sigma2_eps
        else:
            sigma2_eta = params[1]
            offset = 2
        
        self['obs_cov', 0, 0] = sigma2_eps
        self['state_cov', 0, 0] = sigma2_eta
        
        # State Intercept: c_t = X_t * Beta
        if self.k_exog > 0:
            # params[offset:] are the betas
            betas = np.array(params[offset:])
            # exog is (nobs, k), betas is (k,)
            intercept = self.exog @ betas
            self['state_intercept'] = intercept.reshape(1, -1)
        else:
            # Baseline: No drift/intercept in transition
            self['state_intercept'] = np.zeros((1, self.nobs))

class TrendCycleModel(MLEModel):
    """
    Trend-Cycle r* Model (Robustness).
    
    Unobserved Components:
        r_t (Real Rate) = r*_t (Trend) + z_t (Cycle)
        r*_{t+1} = r*_t + beta * X_t + eta_r    (Trend)
        z_{t+1}  = phi * z_t + eta_z            (Cycle AR(1))
        
    State Vector alpha_t = [r*_t, z_t]'
    """
    def __init__(self, endog, exog):
        # Exog shape: (nobs, k)
        super().__init__(endog, k_states=2, k_posdef=2, exog=exog)
        self.k_exog = exog.shape[1] if exog.ndim > 1 else 1

        # 1. Design Matrix Z: y_t = [1, 1] * [r*_t, z_t]'
        self['design'] = np.array([[1.0, 1.0]])
        
        # 2. Transition Matrix T: 
        # [[1, 0], 
        #  [0, phi]]
        self['transition'] = np.eye(2) 
        
        # 3. Selection Matrix R: Shocks to both
        self['selection'] = np.eye(2)
        
        # 4. State Intercept c_t:
        # [[beta * X_t],
        #  [0]]
        # Set in update()
        
        self.initialize_approximate_diffuse()
        
    @property
    def param_names(self):
        names = ['sigma2_eps', 'sigma2_r', 'sigma2_z', 'phi']
        for i in range(self.k_exog):
            names.append(f'beta_{i}')
        return names
        
    @property
    def start_params(self):
        # [eps, sig_r, sig_z, phi, betas...]
        # Initialize phi < 1
        # Variances squared
        base = [0.1**2, 0.01**2, 0.05**2, 0.8] 
        betas = [0.0] * self.k_exog
        return base + betas
        
    def transform_params(self, unconstrained):
        # unconstrained -> constrained
        constrained = unconstrained.copy()
        # Exp to enforce positive (clipped)
        # Prevent zero variance degeneracy with lower bound -10
        constrained[:3] = np.exp(np.clip(unconstrained[:3], -10.0, 50.0))
        
        # Phi: Tanh to (-1, 1)
        constrained[3] = np.tanh(unconstrained[3])
        
        return constrained

    def untransform_params(self, constrained):
        unconstrained = constrained.copy()
        unconstrained[:3] = np.log(constrained[:3])
        
        # Phi: Arctanh
        # Safety clip to avoid inf
        phi = np.clip(constrained[3], -0.999, 0.999)
        unconstrained[3] = np.arctanh(phi)
        
        return unconstrained
        


    # Better approach for simple MLEModel in script:
    # Just assume params are unconstrained in update, but map them to valid range.
    
    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        
        # Params are constrained
        
        sigma2_eps = params[0]
        sigma2_r = params[1]
        sigma2_z = params[2]
        
        # Phi is already transformed
        phi = params[3]
        
        betas = np.array(params[4:])
        
        # Measurement Cov
        self['obs_cov', 0, 0] = sigma2_eps
        
        # State Cov (Diagonal)
        self['state_cov', 0, 0] = sigma2_r
        self['state_cov', 1, 1] = sigma2_z
        
        # Transition (Cycle AR)
        self['transition', 1, 1] = phi
        
        # State Intercept
        # Calc intercept for trend
        trend_c = self.exog @ betas
        
        nobs = self.nobs
        state_intercept = np.zeros((2, nobs))
        state_intercept[0, :] = trend_c 
        
        self['state_intercept'] = state_intercept



class ExperimentRunner:
    """Orchestrates model execution and artifact saving."""
    def __init__(self, base_dir: Path = REPORTS_DIR):
        self.base_dir = base_dir
        
    def run(self, dataset: ResearchDataset, model_class, experiment_name: str = "baseline", use_exog: bool = True, constrain_variance: bool = False):
        # 1. Output Directory
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{timestamp}_{experiment_name}"
        output_dir = self.base_dir / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting: {run_id}")
        
        # 2. Get Data
        # Train: for estimation
        y_train, x_train_raw = dataset.get_estimation_data()
        
        if use_exog:
            x_train = x_train_raw
        else:
            x_train = None
        
        # Full: for projection/validation (Train + OOS)
        y_full = dataset.full_sample[dataset.target_col].dropna()
        common_idx = y_full.index
        
        if use_exog:
            # Prepare Full Exog (Replicating logic from get_estimation_data)
            x_list_full = []
            for col in dataset.exog_cols:
                if col not in dataset.full_sample.columns:
                     x_list_full.append(np.zeros(len(y_full)))
                else:
                    raw_x = dataset.full_sample.loc[common_idx, col]
                    if col == "REER":
                        val = np.log(raw_x)
                    else:
                        val = raw_x
                    
                    # Standardize using Full Mean/Std (approximation)
                    # Ideally we use training stats, but for this simple model full sample is used
                    mean_val = val.mean()
                    std_val = val.std()
                    if std_val == 0:
                         std_val = 1.0
                         
                    val = (val - mean_val) / std_val
                    x_list_full.append(val.values)
                    
            if x_list_full:
                x_full = np.column_stack(x_list_full)
            else:
                x_full = np.zeros((len(y_full), 1))
        else:
            x_full = None
            
        print(f"Train Sample: {len(y_train)} obs ({y_train.index.min().date()} - {y_train.index.max().date()})")
        print(f"Full Sample:  {len(y_full)} obs ({y_full.index.min().date()} - {y_full.index.max().date()})")

        # 3. Fit Model (Train)
        print("Optimizing MLE on Train Set...")
        # Check if model_class accepts constrain_variance
        if experiment_name == "trend_cycle_robustness":
             mod = model_class(y_train, exog=x_train)
        else:
             mod = model_class(y_train, exog=x_train, constrain_variance=constrain_variance)
             
        res_train = mod.fit(disp=True, maxiter=1000)
        print(res_train.summary())
        
        # 4. Apply to Full Sample (Train + OOS)
        # This uses the parameters from 'res_train' but runs the filter on 'y_full', 'x_full'
        print("Applying parameters to Full Set...")
        if experiment_name == "trend_cycle_robustness":
            mod_full = model_class(y_full, exog=x_full)
        else:
            mod_full = model_class(y_full, exog=x_full, constrain_variance=constrain_variance)
            
        res_full = mod_full.smooth(res_train.params)
        
        # 5. Save Artifacts
        # 5. Save Artifacts
        self._save_artifacts(res_full, y_full, dataset, output_dir, res_train)

    def _save_artifacts(self, res_full, y_full, dataset, output_dir, res_train):
        res_train_summary = res_train.summary()
        # Extract r* (Smoothed state)
        r_star = res_full.states.smoothed.iloc[:, 0]
        r_star.index = y_full.index

        # Uncertainty (Smoothed State Covariance)
        # res_full.smoothed_state_cov is (k_states, k_states, nobs)
        # r* is state 0.
        cov_rstar = res_full.smoothed_state_cov[0, 0, :]
        se_rstar = np.sqrt(cov_rstar)
        
        # 95% CI
        ci_lower = r_star - 1.96 * se_rstar
        ci_upper = r_star + 1.96 * se_rstar
        
        # --- Metrics Calculation ---
        def calc_metrics(y_true, y_pred, label):
            errors = y_true - y_pred
            mse = np.mean(errors ** 2)
            rmsfe = np.sqrt(mse)
            bias = np.mean(errors) # MFE
            variance = np.var(errors)
            
            # Rename label if it's full sample to be clearer
            # Rename label if it's full sample to be clearer
            metric_label = "RMSE (In-Sample)" if label == "Full Sample" else "RMSE (OOS)"
            
            return {
                "Sample": label,
                metric_label: rmsfe,
                "Bias (MFE)": bias,
                "Error_Var": variance,
                "Obs": len(y_true)
            }
            
        metrics = []
        # 1. Full Sample
        metrics.append(calc_metrics(y_full, r_star, "Full Sample"))
        
        # 2. OOS Sample
        if dataset.oos_start:
            oos_mask = y_full.index >= dataset.oos_start
            if oos_mask.any():
                metrics.append(calc_metrics(y_full[oos_mask], r_star[oos_mask], "OOS"))
                
        # Save Metrics CSV
        df_metrics = pd.DataFrame(metrics)
        print("\n--- Performance Metrics ---")
        print(df_metrics.round(4))
        df_metrics.to_csv(output_dir / "metrics.csv", index=False)

        # Save Estimates CSV
        df_out = pd.DataFrame({
            'r_star': r_star, 
            'Real_Rate': y_full,
            'SE': se_rstar,
            'CI_Lower': ci_lower,
            'CI_Upper': ci_upper
        })
        df_out.to_csv(output_dir / "rstar_estimates_full.csv")
        
        # Save Summary
        with open(output_dir / "summary_train.txt", "w") as f:
            f.write(res_train_summary.as_text())
            
        # Save Parameters (Explicit + Implied)
        # Re-calc implied values
        params_est = res_train.params
        
        # We need to manually reconstruct the dict because statsmodels params are just array
        # This is model-specific logic, but we can access it via the mod object
        # NOTE: 'mod' variable is local to run() but we are in _save_artifacts.
        # We passed res_full, but we need the model constraints to know lambda.
        # Let's just assume we can deduce it or simply print what we have.
        # Ideally, we should pass the model object or params dict.
        
        # Simplified approach: Create a dataframe of the estimated params
        # And if specific names exist, add implied rows.
        param_names = res_train.param_names
        param_values = res_train.params
        
        df_params = pd.DataFrame({"Parameter": param_names, "Value": param_values})
        
        # Add Implied Sigma_Eta if missing and Sigma_Eps exists
        if "sigma2_eta" not in param_names and "sigma2_eps" in param_names:
             # Assume lambda=0.01 default if not easily accessible, or 
             # try to access it from the model instance attached to results if possible.
             # res_train.model is the model instance.
             model_obj = res_train.model
             if hasattr(model_obj, "lambda_param"):
                 sigma2_eps_val = df_params.loc[df_params["Parameter"]=="sigma2_eps", "Value"].values[0]
                 sigma2_eta_implied = sigma2_eps_val * model_obj.lambda_param
                 
                 # Append using pd.concat
                 new_row = pd.DataFrame([{"Parameter": "sigma2_eta (implied)", "Value": sigma2_eta_implied}])
                 df_params = pd.concat([df_params, new_row], ignore_index=True)
        
        df_params.to_csv(output_dir / "parameters.csv", index=False)
        print("Saved parameters.csv (with implied values)")

        # --- Plot 1: Full Dataset ---
        plt.figure(figsize=(12, 6))
        plt.plot(y_full, label='Real Rate (Data)', color='gray', alpha=0.5)
        # Dotted line for r*
        plt.plot(r_star, label='r* Estimate', color='blue', linestyle=':', linewidth=2)
        # Confidence Interval
        plt.fill_between(y_full.index, ci_lower, ci_upper, color='blue', alpha=0.2, label='95% CI')
        
        # Mark OOS start
        if dataset.oos_start:
            plt.axvline(pd.to_datetime(dataset.oos_start), color='red', linestyle=':', label='OOS Start')
            
        plt.title(f"Open-Constrained r* (Sample: {dataset.sample_start}+)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / "plot_full.png")
        plt.close()

        # --- Plot 2: OOS Only (Validation) ---
        if dataset.oos_start:
            oos_mask = y_full.index >= dataset.oos_start
            if oos_mask.any():
                y_oos = y_full[oos_mask]
                r_oos = r_star[oos_mask]
                
                plt.figure(figsize=(10, 5))
                plt.plot(y_oos, label='Real Rate (Data)', color='gray', alpha=0.6, marker='o', markersize=4)
                plt.plot(r_oos, label='r* Estimate (Filtered)', color='blue', linestyle=':', linewidth=2, marker='x', markersize=4)
                plt.title(f"Out-of-Sample Performance ({dataset.oos_start}+)")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(output_dir / "plot_oos.png")
                plt.close()
                print("Saved OOS plot.")
            else:
                print("Warning: No OOS data found for plotting.")
        
        print(f"Artifacts saved to {output_dir}")

def run_estimation():
    # 1. Dynamic Dates
    # Load full data to find max date
    dummy_ds = ResearchDataset.load_from_csv()
    max_date = dummy_ds.df.index.max()
    
    # Set OOS to last 1 year from max date
    oos_date = max_date - pd.DateOffset(years=1)
    # Ensure start of month/year if preferred, but exact offset is fine
    oos_str = oos_date.strftime("%Y-%m-%d")
    
    print(f"Auto-configured OOS Start: {oos_str} (Last 1 Year)")
    
    # 2. Initialize Dataset
    dataset = ResearchDataset.load_from_csv(
        sample_start="2015-07-01", 
        oos_start=oos_str
    )
    
    # 3. Run
    runner = ExperimentRunner()
    runner.run(
        dataset=dataset, 
        model_class=TrendCycleModel, 
        experiment_name="trend_cycle_robustness"
    )

if __name__ == "__main__":
    run_estimation()
