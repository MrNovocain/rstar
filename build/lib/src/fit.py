"""
fit.py

Driver script to estimate r* models.

Usage:
    python src/fit.py --model baseline
    python src/fit.py --model open
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# Add src to path to allow imports if run from root
sys.path.append("src")

# Import from baseline.py
# Note: In a real project, we might split these files, but for the sprint we use baseline.py
from models.baseline import ResearchDataset, ExperimentRunner, OpenRStarModel, TrendCycleModel

def main():
    parser = argparse.ArgumentParser(description="Fit r* models.")
    parser.add_argument("--model", type=str, required=True, choices=["baseline", "open", "trend_cycle"], 
                        help="Model to fit: 'baseline' (Local Level), 'open' (Constrained), or 'trend_cycle'")
    parser.add_argument("--smooth", action="store_true", help="Apply variance constraint to smooth r*")
    
    args = parser.parse_args()
    
    print(f"Initializing {args.model} experiment...")
    
    # 1. Load Dataset
    # We rely on ResearchDataset defaults (2015-07 start, dynamic OOS)
    # But let's check if we need to adjust dates based on config?
    # For now, use the defaults in ResearchDataset.load_from_csv
    
    # Check if data exists
    data_path = Path("data/processed/dataset.csv")
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run 'make data' first.")
        sys.exit(1)
        
    dataset = ResearchDataset.load_from_csv(path=data_path)
    
    # 2. Configure Experiment
    runner = ExperimentRunner()
    
    if args.model == "baseline":
        # Baseline: Local Level Model (OpenRStarModel with use_exog=False)
        print(f"Running Baseline Local Level Model (Smooth={args.smooth})...")
        runner.run(
            dataset=dataset,
            model_class=OpenRStarModel,
            experiment_name="baseline_local_level",
            use_exog=False,
            constrain_variance=args.smooth
        )
        
    elif args.model == "open":
        # Open: Open-Constrained Model (OpenRStarModel with use_exog=True)
        print(f"Running Open-Economy Constrained Model (Smooth={args.smooth})...")
        exp_name = "open_constrained_smooth" if args.smooth else "open_constrained"
        runner.run(
            dataset=dataset,
            model_class=OpenRStarModel,
            experiment_name=exp_name,
            use_exog=True,
            constrain_variance=args.smooth
        )
        
    elif args.model == "trend_cycle":
        # Trend Cycle Model (Robustness)
        print("Running Trend-Cycle Model...")
        runner.run(
            dataset=dataset,
            model_class=TrendCycleModel,
            experiment_name="trend_cycle",
            use_exog=True # TrendCycle uses exog for trend drift
        )

if __name__ == "__main__":
    main()
