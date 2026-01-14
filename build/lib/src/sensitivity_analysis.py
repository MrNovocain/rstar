
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.append("src")

from models.baseline import ResearchDataset, OpenRStarModel

def run_sensitivity():
    print("Running Sensitivity Analysis for Smoothness Parameter (Lambda)...")
    
    # 1. Load Data
    path = Path("data/processed/dataset.csv")
    dataset = ResearchDataset.load_from_csv(path=path, sample_start="2017-04-01")
    y_train, x_train = dataset.get_estimation_data()
    
    # 2. Define Grid
    # lambda = var_eta / var_eps
    # Small lambda = Stiff trend (High smoothness)
    # Large lambda = Wobbly trend (Low smoothness)
    lambda_grid = [0.001, 0.01, 0.05, 0.1, 1.0]
    
    results = {}
    r_star_paths = pd.DataFrame(index=y_train.index)
    r_star_paths["Real_Rate"] = y_train
    
    coeffs = []

    for lam in lambda_grid:
        print(f"\nFitting with lambda={lam}...")
        mod = OpenRStarModel(y_train, exog=x_train, constrain_variance=True, lambda_param=lam)
        res = mod.fit(disp=False, maxiter=1000)
        
        # Store r*
        r_star = res.states.smoothed.iloc[:, 0]
        r_star_paths[f"lambda_{lam}"] = r_star
        
        # Store Coeffs
        beta_reer = res.params["beta_0"]
        beta_reserves = res.params["beta_1"]
        sigma_eps = res.params["sigma2_eps"]
        coeffs.append({
            "Lambda": lam,
            "Beta_REER": beta_reer,
            "Beta_Reserves": beta_reserves,
            "Sigma_Eps": sigma_eps,
            "LogLikelihood": res.llf
        })
        
        print(f"  Beta_REER: {beta_reer:.4f}, Beta_Reserves: {beta_reserves:.4f}")

    # 3. Save Results
    out_dir = Path("reports/sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_coeffs = pd.DataFrame(coeffs)
    df_coeffs.to_csv(out_dir / "coefficients.csv", index=False)
    r_star_paths.to_csv(out_dir / "rstar_paths.csv")
    
    print("\n--- Sensitivity Results ---")
    print(df_coeffs)

    # 4. Plot R* Paths
    plt.figure(figsize=(12, 6))
    plt.plot(r_star_paths["Real_Rate"], label="Real Rate", color="gray", alpha=0.3, linewidth=1, linestyle="--")
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(lambda_grid)))
    
    for i, lam in enumerate(lambda_grid):
        col = f"lambda_{lam}"
        plt.plot(r_star_paths[col], label=f"lambda={lam}", linewidth=2, color=colors[i])
        
    plt.title("Sensitivity of r* to Smoothness Constraint (Lambda)")
    plt.ylabel("r* (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "sensitivity_plot.png")
    print(f"Saved plot to {out_dir / 'sensitivity_plot.png'}")
    
    # 5. Plot Coefficients
    plt.figure(figsize=(10, 5))
    plt.plot(df_coeffs["Lambda"], df_coeffs["Beta_REER"], marker='o', label="Beta REER")
    plt.plot(df_coeffs["Lambda"], df_coeffs["Beta_Reserves"], marker='x', label="Beta Reserves")
    plt.xscale("log")
    plt.xlabel("Lambda (Log Scale)")
    plt.ylabel("Coefficient Value")
    plt.title("Stability of Coefficients vs Lambda")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "coefficients_plot.png")

if __name__ == "__main__":
    run_sensitivity()
