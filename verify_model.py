import sys
sys.path.append("src")
from models.baseline import ResearchDataset, OpenRStarModel
import numpy as np
import pandas as pd

# 1. Load Data
try:
    ds = ResearchDataset.load_from_csv()
    y, x = ds.get_estimation_data()
    print(f"Data Loaded. y shape: {y.shape}")
    print(f"Exog shape: {x.shape}")
    print(f"Dataset Exog Cols: {ds.exog_cols}")
except Exception as e:
    print(f"Data Load Failed: {e}")
    # Mock data for structure test
    y = pd.Series(np.random.randn(100))
    x = np.random.randn(100, 2)
    print("Using Mock Data")

# 2. Check Model Init
mod = OpenRStarModel(y, exog=x, constrain_variance=True)
print(f"Model initialized. k_exog: {mod.k_exog}")

# 3. Check Degeneracy Fix (Expect > 0 even for large negative input)
unconstrained = np.array([-100.0, -100.0, 0.0, 0.0]) # [eps, eta, beta1, beta2]
constrained = mod.transform_params(unconstrained)
print(f"Input: -100.0 -> Constrained Sigma2: {constrained[0]}")
expected_min = np.exp(-10.0)
print(f"Expected Min: {expected_min}")

if constrained[0] >= expected_min * 0.99:
    print("SUCCESS: Variance is lower bounded.")
else:
    print("FAILURE: Variance is too small.")

if mod.k_exog == 2:
    print("SUCCESS: Reserves are included (k_exog=2).")
else:
    print(f"FAILURE: k_exog is {mod.k_exog}")
