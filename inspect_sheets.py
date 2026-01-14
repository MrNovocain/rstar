
import pandas as pd
from pathlib import Path

path = Path("data/raw/safe/safe_ora_2015.xls")
with open("xls_sheets.txt", "w", encoding="utf-8") as out:
    if path.exists():
        xl = pd.ExcelFile(path)
        out.write(f"Sheet names for {path.name}: {xl.sheet_names}\n")
        for sheet in xl.sheet_names:
            df = xl.parse(sheet, header=None)
            out.write(f"\n--- Sheet: {sheet} ---\n")
            out.write(f"Shape: {df.shape}\n")
            out.write(df.iloc[:10, :10].to_string() + "\n")
    else:
        out.write("File not found")
