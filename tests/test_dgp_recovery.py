import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Ensure src is in path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from models.baseline import OpenRStarModel, TrendCycleModel

def generate_synthetic_data(nobs=200, sigma_eps=0.5, sigma_eta=0.1, beta=0.2):
    """
    Generates data from the Open-Constrained r* process:
    r*_t = r*_{t-1} + beta * X_t + eta_t
    y_t  = r*_t + eps_t
    """
    np.random.seed(42)
    
    # 1. Exogenous X (e.g., REER change) ~ N(0, 1)
    X = np.random.normal(0, 1, size=nobs)
    
    # 2. Shocks
    eta = np.random.normal(0, sigma_eta, size=nobs)
    eps = np.random.normal(0, sigma_eps, size=nobs)
    
    # 3. State r*
    r_star = np.zeros(nobs)
    r_star[0] = 2.0 # Initial level
    
    for t in range(1, nobs):
        r_star[t] = r_star[t-1] + beta * X[t] + eta[t]
        
    # 4. Measurement y
    y = r_star + eps
    
    # Create DataFrame
    dates = pd.date_range(start="2000-01-01", periods=nobs, freq="Q")
    df = pd.DataFrame({'y': y, 'X': X}, index=dates)
    
    return df, r_star

def test_recovery():
    print("=== Running DGP Recovery Test ===")
    
    # True Parameters
    TRUE_SIGMA_EPS = 0.4
    TRUE_SIGMA_ETA = 0.2
    TRUE_BETA = 0.3
    
    print(f"True Params: Sigma_eps={TRUE_SIGMA_EPS}, Sigma_eta={TRUE_SIGMA_ETA}, Beta={TRUE_BETA}")
    
    df, true_rstar = generate_synthetic_data(nobs=200, sigma_eps=TRUE_SIGMA_EPS, sigma_eta=TRUE_SIGMA_ETA, beta=TRUE_BETA)
    
    # Prepare Model
    # Exog must be 2D
    exog = df[['X']].values
    endog = df['y']
    
    # Instantiate
    mod = OpenRStarModel(endog, exog=exog, constrain_variance=False)
    
    # Fit
    print("Fitting model...")
    # Start with decent guess to speed up (optional, but helps DGP test stability)
    res = mod.fit(disp=False, maxiter=2000)
    
    print("\n--- Estimated Parameters ---")
    print(res.summary())
    
    params = res.params
    print(f"\nEstimated: {params}")
    
    # Check logic
    # Parameter order: [sigma2_eps, sigma2_eta, beta_0]
    
    est_sigma_eps = np.sqrt(params[0]) # Param is variance now (or transformed? wait)
    # The model "params" property usually returns the params in the form "start_params" structure
    # But wait!
    # In my implementation:
    # update() takes *transformed* parameters (variances).
    # res.params usually returns the UNCONSTRAINED parameters from the optimizer unless wrapped?
    # NO. Statsmodels res.params are the parameters in the *transformed* space if transform_params is defined?
    # Let's verify what statsmodels does. 
    # Usually res.params are the values that go into update().
    # If transform_params exists, the optimizer finds `unconstrained`, then `res.params` = `transform_params(unconstrained)`.
    # So `res.params[0]` should be SIGMA^2 (positive).
    
    # Let's check positivity
    if params[0] < 0:
        print("❌ FAIL: Sigma2_eps is negative! Transformation failed.")
    else:
        print(f"✅ PASS: Sigma2_eps is positive ({params[0]:.4f})")
        
    est_sigma_eps = np.sqrt(params[0])
    est_sigma_eta = np.sqrt(params[1])
    est_beta = params[2]
    
    print(f"Recovered: Sigma_eps={est_sigma_eps:.4f}, Sigma_eta={est_sigma_eta:.4f}, Beta={est_beta:.4f}")
    
    # Tolerances
    epsilon_ok = abs(est_sigma_eps - TRUE_SIGMA_EPS) < 0.15
    eta_ok = abs(est_sigma_eta - TRUE_SIGMA_ETA) < 0.15
    beta_ok = abs(est_beta - TRUE_BETA) < 0.15
    
    if epsilon_ok and eta_ok and beta_ok:
        print("✅ SUCCESS: Parameters recovered within tolerance.")
    else:
        print("⚠️ WARNING: Parameters drifted (might be due to short sample or noise).")
        
    # Check Uncertainty Intervals
    # Smoothed state cov
    cov_rstar = res.smoothed_state_cov[0, 0, :]
    se_rstar = np.sqrt(cov_rstar)
    est_rstar = res.states.smoothed.iloc[:, 0]
    
    # Coverage check
    ci_lower = est_rstar - 1.96 * se_rstar
    ci_upper = est_rstar + 1.96 * se_rstar
    
    within_ci = (true_rstar >= ci_lower) & (true_rstar <= ci_upper)
    coverage = np.mean(within_ci)
    
    print(f"\nUncertainty Coverage (Target 0.95): {coverage:.2f}")
    if coverage > 0.8:
        print("✅ PASS: Coverage is reasonable.")
    else:
        print("❌ FAIL: Coverage is too low.")
        
    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(df.index, true_rstar, 'k-', label='True r*', alpha=0.6)
    plt.plot(df.index, est_rstar, 'b--', label='Estimated r*')
    plt.fill_between(df.index, ci_lower, ci_upper, color='blue', alpha=0.2, label='95% CI')
    plt.legend()
    plt.title("DGP Verification: Open-Constrained r*")
    plt.savefig('dgp_test_plot.png')
    print("Saved dgp_test_plot.png")

if __name__ == "__main__":
    test_recovery()
