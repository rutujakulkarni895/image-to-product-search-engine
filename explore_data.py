import pandas as pd
from pathlib import Path
import os

# Check all files in the workspace
data_folder = Path("data")
root = Path(".")

print("All CSV files in project:")
for f in root.rglob("*.csv"):
    print(f"  {f}")
    try:
        df = pd.read_csv(f)
        cols = list(df.columns)
        print(f"    Columns: {cols[:5]}...")
        print(f"    Rows: {len(df)}")
    except Exception as e:
        print(f"    Error: {e}")
    print()
