import pandas as pd
from pathlib import Path

# Load the feature-engineered data
df = pd.read_csv("data/processed/cement_features.csv")

# Check inventory balance
expected_closing = (
    df["opening_inventory_tonnes"]
    + df["deliveries_tonnes"]
    - df["consumed_tonnes"]
)
df["inventory_check"] = (
    (df["closing_inventory_tonnes"] - expected_closing).abs() > 0.01
)

# Operational KPI flags (working definitions)
df["stockout"] = df["closing_inventory_tonnes"] <= 0
df["overstocking"] = df["closing_inventory_tonnes"] > df["silo_capacity"]
df["waste_risk"] = df["closing_inventory_tonnes"] >= 0.90 * df["silo_capacity"]
df["idle"] = df["consumed_tonnes"] == 0
df["pour_disrupt"] = df["planned_pour_tonnes"] > df["consumed_tonnes"]

# Print the number of records flagged for each KPI
kpis = [
    "stockout",
    "overstocking",
    "waste_risk",
    "idle",
    "pour_disrupt",
    "inventory_check",
]

print("KPI analysis")
for kpi in kpis:
    print(f"{kpi}: {df[kpi].sum()} records")

# Save the data with KPI flags
output = Path("reports/kpi_record_flags.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print(f"\nSaved KPI results to: {output}")

