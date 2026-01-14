import sys
sys.path.append("src")
from models.baseline import ResearchDataset, OpenRStarModel, ExperimentRunner

# 1. Load Data
ds = ResearchDataset.load_from_csv()

# 2. Run Open Model
runner = ExperimentRunner()
print("Fitting Open-Constrained to check parameters.csv...")
runner.run(ds, OpenRStarModel, experiment_name="test_open_sigma", use_exog=True, constrain_variance=True)
