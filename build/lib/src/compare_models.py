import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import glob

def load_latest_result(pattern):
    # Find latest directory matching pattern in reports/experiments
    base_dir = Path("reports/experiments")
    dirs = sorted(glob.glob(str(base_dir / f"*_{pattern}")), reverse=True)
    if not dirs:
        print(f"No experiments found for {pattern}")
        return None
    
    latest_dir = Path(dirs[0])
    csv_path = latest_dir / "rstar_estimates_full.csv"
    if not csv_path.exists():
        print(f"No CSV found in {latest_dir}")
        return None
        
    print(f"Loading {pattern} from {latest_dir.name}")
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    return df

def main():
    df_base = load_latest_result("baseline_local_level")
    df_open = load_latest_result("open_constrained")
    df_open_smooth = load_latest_result("open_constrained_smooth")
    
    # Merge
    combined = pd.DataFrame({
        "Real_Rate": df_base["Real_Rate"], 
        "Baseline_r*": df_base["r_star"],
        "Open_Degenerate_r*": df_open["r_star"] if df_open is not None else None,
        "Open_Smooth_r*": df_open_smooth["r_star"] if df_open_smooth is not None else None
    })
    
    # Plot
    plt.figure(figsize=(12, 6))
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Baseline (Volatile)
    plt.plot(combined.index, combined["Baseline_r*"], label="Baseline (Volatile)", linewidth=4, color="lightblue", alpha=0.8)
    
    # Real Rate (Proxy) - Plot ON TOP or with markers
    plt.plot(combined.index, combined["Real_Rate"], label="Real Rate (Proxy)", color="black", linewidth=1, linestyle="--", alpha=0.7)
    
    # Smooth (Sound)
    if "Open_Smooth_r*" in combined.columns:
        plt.plot(combined.index, combined["Open_Smooth_r*"], label="Open-Constrained (Smooth)", linewidth=3, color="red")
    
    plt.title("Comparison: Baseline vs Sound Open-Constrained r* Estimates")
    plt.ylabel("Rate (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    out_path = Path("reports/model_comparison.png")
    plt.savefig(out_path)
    print(f"Saved comparison plot to {out_path}")
    
    # Stats
    print("\n--- Statistics ---")
    print(combined.describe())
    print("\nCorrelation:")
    print(combined.corr())

if __name__ == "__main__":
    main()
