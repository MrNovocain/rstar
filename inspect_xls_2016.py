
import pandas as pd
from pathlib import Path

path = Path("data/raw/safe/safe_ora_2016.xlsx")
with open("xls_structure_2016.txt", "w", encoding="utf-8") as out:
    if path.exists():
        df = pd.read_excel(path, header=None)
        out.write("--- Structure of safe_ora_2016.xlsx ---\n")
        out.write(f"Shape: {df.shape}\n")
        out.write("First 20 rows, first 15 columns:\n")
        out.write(df.iloc[:20, :15].to_string() + "\n")
        
        for idx, row in df.iterrows():
            if any("Foreign currency reserves" in str(cell) or "外汇储备" in str(cell) for cell in row):
                out.write(f"\nMatch found at row {idx}:\n")
                out.write(row.to_string() + "\n")
    else:
        out.write("File not found")
