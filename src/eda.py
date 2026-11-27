import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset
DATA_PATH = PROJECT_DIR / "data" / "processed" / "cement_cleaned.csv"

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

print("\n CEMENT DATA EDA ")

# 1. Dataset overview
print("\n1. Dataset Overview")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# 2. Consumption by cement type
print("\n2. Consumption by Cement Type")
print(
    df.groupby("cement_type")["consumed_tonnes"]
    .sum()
    .sort_values(ascending=False)
)

# 3. Consumption by site
print("\n3. Consumption by Site")
print(
    df.groupby("site_id")["consumed_tonnes"]
    .sum()
    .sort_values(ascending=False)
)

# 4. Monthly consumption trend
monthly_consumption = (
    df.set_index("date")
    .resample("ME")["consumed_tonnes"]
    .sum()
)

plt.figure(figsize=(12, 5))
monthly_consumption.plot()
plt.title("Monthly Cement Consumption Trend")
plt.xlabel("Date")
plt.ylabel("Consumption (Tonnes)")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "artifacts" / "monthly_consumption.png")
plt.show()

# 5. Consumption by cement type
type_consumption = df.groupby("cement_type")["consumed_tonnes"].sum()

plt.figure(figsize=(8, 5))
type_consumption.plot(kind="bar")
plt.title("Total Consumption by Cement Type")
plt.xlabel("Cement Type")
plt.ylabel("Consumption (Tonnes)")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "artifacts" / "cement_type_consumption.png")
plt.show()

# 6. Planned vs actual consumption
plt.figure(figsize=(8, 5))
plt.scatter(
    df["planned_pour_tonnes"],
    df["consumed_tonnes"],
    alpha=0.3
)
plt.title("Planned vs Actual Cement Consumption")
plt.xlabel("Planned Pour (Tonnes)")
plt.ylabel("Consumed (Tonnes)")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "artifacts" / "planned_vs_consumed.png")
plt.show()

# 7. Weather relationship
plt.figure(figsize=(8, 5))
plt.scatter(df["rain_mm"], df["consumed_tonnes"], alpha=0.3)
plt.title("Rainfall vs Cement Consumption")
plt.xlabel("Rainfall (mm)")
plt.ylabel("Consumption (Tonnes)")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "artifacts" / "rainfall_consumption.png")
plt.show()

# 7. Rainfall correlation analysis
print("\nRainfall Correlation:")
correlation = df['rain_mm'].corr(df['consumed_tonnes'])
print(correlation)

print("\nEDA completed successfully.")
