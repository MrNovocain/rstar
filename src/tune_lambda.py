
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append("src")

from models.baseline import ResearchDataset, OpenRStarModel

def tune_lambda():
    print("Tuning Smoothness Parameter (Lambda) via Rolling OOS...")
    
    # 1. Load Data
    path = Path("data/processed/dataset.csv")
    dataset = ResearchDataset.load_from_csv(path=path, sample_start="2017-04-01")
    y_full, x_full_raw = dataset.get_estimation_data()
    # Note: get_estimation_data returns 'full_sample' logic if no sample_end is set in dataset load (except OOS arg)
    # Actually ResearchDataset separates OOS. Let's load everything without OOS flag for manual rolling.
    
    raw_df = dataset.full_sample 
    y = raw_df[dataset.target_col].dropna()
    common_idx = y.index
    
    # Prepare X (Standardized)
    x_list = []
    for col in dataset.exog_cols:
        if col in raw_df.columns:
            val = raw_df.loc[common_idx, col]
            val = (val - val.mean()) / val.std() # Simple full-sample standardization for tuning context
            x_list.append(val.values)
        else:
             x_list.append(np.zeros(len(y)))
    x_exog = np.column_stack(x_list)
    
    # 2. Setup Rolling Window
    # Initial window = 36 months (3 years)
    min_obs = 36
    total_obs = len(y)
    
    lambda_grid = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0]
    
    results = []

    for lam in lambda_grid:
        print(f"\nTesting lambda={lam}...")
        errors = []
        
        # Expanding Window Cross-Validation
        for t in range(min_obs, total_obs):
            # Train on 0...t-1
            y_train = y.iloc[:t]
            x_train = x_exog[:t, :]
            
            # Test on t
            y_test = y.iloc[t]
            x_test = x_exog[t, :] # Need x_t for prediction if in transition? 
            # Wait, r*[t+1] = r*[t] + beta*X[t+1]... 
            # Our model: r*[t] = r*[t-1] + beta*X[t] + eta[t]
            # y[t] = r*[t] + eps[t]
            # To forecast y[t], we need E[r*[t]|t-1]
            # E[r*[t]|t-1] = E[r*[t-1]|t-1] + beta * X[t]
            
            # Fit Model
            mod = OpenRStarModel(y_train, exog=x_train, constrain_variance=True, lambda_param=lam)
            try:
                # We can reuse params from previous step to speed up? For now, re-estimate.
                res = mod.fit(disp=False, maxiter=200) # Fast fit
                
                # Predict Step
                # Get filtered state at t-1
                filtered_state = res.states.filtered.iloc[-1, 0] # r*[t-1]
                
                # Get Beta
                betas = np.array([res.params[f"beta_{i}"] for i in range(mod.k_exog)])
                
                # Forecast r*[t]
                # x_test is X[t]
                drift = np.dot(x_test, betas)
                pred_r_star = filtered_state + drift
                
                # Forecast y[t] (E[eps]=0)
                pred_y = pred_r_star
                
                error = y_test - pred_y
                errors.append(error)
            except:
                pass
        
        if errors:
            rmsfe = np.sqrt(np.mean(np.array(errors)**2))
            print(f"  RMSFE: {rmsfe:.4f}")
            results.append({"Lambda": lam, "RMSFE": rmsfe})

    # 3. Save & Plot
    out_dir = Path("reports/tuning")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_res = pd.DataFrame(results)
    df_res.to_csv(out_dir / "lambda_tuning.csv", index=False)
    
    best_lambda = df_res.loc[df_res["RMSFE"].idxmin()]
    print("\n--- Tuning Results ---")
    print(df_res)
    print(f"\nOptimal Lambda: {best_lambda['Lambda']} (RMSFE: {best_lambda['RMSFE']:.4f})")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(df_res["Lambda"], df_res["RMSFE"], marker='o')
    plt.xscale("log")
    plt.xlabel("Lambda (Smoothness Parameter)")
    plt.ylabel("Rolling 1-Step-Ahead RMSFE")
    plt.title("Constraint Tuning: Optimal Lambda minimizes Forecast Error")
    plt.axvline(best_lambda['Lambda'], color='red', linestyle='--', label=f"Optimal: {best_lambda['Lambda']}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "tuning_plot.png")

if __name__ == "__main__":
    tune_lambda()
