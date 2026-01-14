import pandas as pd
try:
    df = pd.read_excel("data/raw/safe/safe_ora_2023.xlsx")
    print("Excel Columns:", df.columns.tolist())
    print(df.head(10))
except Exception as e:
    print(e)
