import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

cleaned = pd.read_csv(ROOT / "data/processed/cement_cleaned.csv")
forecast = pd.read_csv(ROOT / "reports/eight_week_forecast.csv")

cleaned["date"] = pd.to_datetime(cleaned["date"])
forecast["date"] = pd.to_datetime(forecast["date"])

# Get the latest inventory position for each site and cement type
latest = (
    cleaned.sort_values("date")
    .groupby(["site_id", "cement_type"])
    .tail(1)
    [["site_id", "cement_type",
      "closing_inventory_tonnes", "silo_capacity"]]
)

results = []

for _, row in forecast.sort_values("date").groupby(
    ["site_id", "cement_type"]
):
    site = row["site_id"].iloc[0]
    cement = row["cement_type"].iloc[0]

    stock = latest[
        (latest["site_id"] == site) &
        (latest["cement_type"] == cement)
    ]

    if stock.empty:
        continue

    inventory = float(stock["closing_inventory_tonnes"].iloc[0])
    capacity = float(stock["silo_capacity"].iloc[0])

    for _, item in row.iterrows():
        demand = max(0, float(item["forecast_tonnes"]))

        # Project inventory after forecast demand
        inventory -= demand

        # Working assumptions: 20% safety stock and 80% target capacity
        reorder_point = max(capacity * 0.20, demand)

        reorder_flag = inventory <= reorder_point

        delivery_quantity = (
            max(0, capacity * 0.80 - inventory)
            if reorder_flag else 0
        )

        results.append({
            "site_id": site,
            "cement_type": cement,
            "date": item["date"],
            "forecasted_consumption": demand,
            "sim_inventory": inventory,
            "silo_capacity": capacity,
            "reorder_point": reorder_point,
            "reorder_flag": reorder_flag,
            "recommended_delivery_date": (
                item["date"] if reorder_flag else pd.NaT
            ),
            "recommended_delivery_quantity": delivery_quantity,
            "buffer_applied": 0
        })

results_df = pd.DataFrame(results)

# Save results
output = ROOT / "data/processed"
output.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output / "cement_forecast_results.csv", index=False
)

results_df.to_parquet(
    output / "cement_forecast_results.parquet", index=False
)

print("Inventory simulation completed!")
print("Total records:", len(results_df))
print("Reorder alerts:", results_df["reorder_flag"].sum())
print("Saved inventory forecast files.")