import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(ROOT / "data/processed/cement_cleaned.csv")

# Calculate site-level KPI summary
summary = data.groupby("site_id").agg(
    silo_capacity=("silo_capacity", "max"),
    stockout_pct=(
        "closing_inventory_tonnes",
        lambda x: (x <= 0).mean() * 100
    ),
    overcapacity_pct=(
        "closing_inventory_tonnes",
        lambda x: (x > data.loc[x.index, "silo_capacity"]).mean() * 100
    )
).reset_index()

output = ROOT / "data/processed/MIG_kpi_summary.csv"
summary.to_csv(output, index=False)

print("KPI summary created!")
print(summary.head())
print("Saved to:", output)