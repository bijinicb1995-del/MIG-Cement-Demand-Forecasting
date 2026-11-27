# ############################################
# SARIMAX MODEL

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from pathlib import Path
import numpy as np

# Load dataset
df = pd.read_csv("data/processed/cement_features.csv")
df["date"] = pd.to_datetime(df["date"])

# Select one site and cement type
site = df["site_id"].iloc[0]
cement = df["cement_type"].iloc[0]

df = df[
    (df["site_id"] == site) &
    (df["cement_type"] == cement)
]

# Aggregate daily consumption
df = df.groupby("date").agg({
    "consumed_tonnes": "sum",
    "planned_pour_tonnes": "sum",
    "rain_mm": "mean",
    "avg_temp_c": "mean"
}).sort_index()


# Keep dates for plotting
dates = df.index

# Use a simple sequential index for SARIMAX
df = df.reset_index(drop=True)

# Target and external variables
y = df["consumed_tonnes"]
X = df[["planned_pour_tonnes", "rain_mm", "avg_temp_c"]]

# Chronological 80:20 split
split = int(len(df) * 0.8)

y_train, y_test = y[:split], y[split:]
X_train, X_test = X[:split], X[split:]

# Train SARIMAX  
model = SARIMAX(
    y_train,
    exog=X_train,
    order=(1, 1, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results = model.fit(disp=False)

# Forecast
forecast = results.get_forecast(
    steps=len(y_test),
    exog=X_test
).predicted_mean

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, forecast))

# MAPE: exclude zero actual values
non_zero = y_test != 0
mape = (
    np.mean(
        np.abs(
            (y_test[non_zero] - forecast[non_zero])
            / y_test[non_zero]
        )
    ) * 100
)

print("Site:", site)
print("Cement type:", cement)
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")

# Plot actual vs forecast
plt.figure(figsize=(12, 5))
plt.plot(dates[split:], y_test.values, label="Actual")
plt.plot(dates[split:], forecast.values, label="Forecast")
plt.title("SARIMAX: Actual vs Forecast")
plt.xlabel("Date")
plt.ylabel("Consumption (tonnes)")
plt.legend()

plt.tight_layout()
plt.savefig("artifacts/sarimax_forecast.png")
plt.show()



# ############################################
# RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestRegressor

# Select features
features = [
    "planned_pour_tonnes",
    "rain_mm",
    "avg_temp_c",
    "month",
    "week_of_year",
    "consumption_lag_1",
    "consumption_lag_7",
    "consumption_rolling_mean_7"
]

# Remove missing values
df_rf = pd.read_csv("data/processed/cement_features.csv")
df_rf["date"] = pd.to_datetime(df_rf["date"])

df_rf = df_rf[
    (df_rf["site_id"] == "SITE_001") &
    (df_rf["cement_type"] == "CEM_I")
].sort_values("date")

df_rf = df_rf.dropna(subset=features + ["consumed_tonnes"])

X = df_rf[features]
y = df_rf["consumed_tonnes"]

# 80:20 split
split = int(len(df_rf) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Predict
rf_forecast = rf_model.predict(X_test)

# Evaluate
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_forecast))

non_zero = y_test != 0
rf_mape = np.mean(
    np.abs((y_test[non_zero] - rf_forecast[non_zero]) /
           y_test[non_zero])
) * 100

print("\nRANDOM FOREST RESULTS")
print("RMSE:", round(rf_rmse, 2))
print("MAPE:", round(rf_mape, 2), "%")

# Plot
plt.figure(figsize=(12, 5))
plt.plot(df_rf["date"].iloc[split:], y_test, label="Actual")
plt.plot(df_rf["date"].iloc[split:], rf_forecast, label="Random Forest")

plt.title("Random Forest: Actual vs Forecast")
plt.xlabel("Date")
plt.ylabel("Consumption (tonnes)")
plt.legend()
plt.tight_layout()

plt.savefig("artifacts/random_forest_forecast.png")
plt.show()


#####################
#eight-week forecasting stage

# Check dataset coverage
print("\nDATASET OVERVIEW")

df_all = pd.read_csv("data/processed/cement_features.csv")

df_all["date"] = pd.to_datetime(df_all["date"])

print("Start date:", df_all["date"].min())
print("End date:", df_all["date"].max())
print("Number of sites:", df_all["site_id"].nunique())
print("Cement types:", df_all["cement_type"].unique())

##########################################
# WEEKLY DEMAND PREPARATION

df_weekly = pd.read_csv("data/processed/cement_features.csv")

df_weekly["date"] = pd.to_datetime(df_weekly["date"])

weekly_demand = (
    df_weekly
    .groupby([
        "site_id",
        "cement_type",
        pd.Grouper(key="date", freq="W")
    ])["consumed_tonnes"]
    .sum()
    .reset_index()
)

print("\nWEEKLY DEMAND")
print(weekly_demand.head())

#save weekly dataset
print("Total weekly records:", len(weekly_demand))

weekly_demand.to_csv(
    "data/processed/weekly_demand.csv",
    index=False
)
print("Weekly dataset saved successfully.")


##################################################
# 8 WEEK DEMAND FORECAST

from statsmodels.tsa.statespace.sarimax import SARIMAX

weekly = pd.read_csv("data/processed/weekly_demand.csv")
weekly["date"] = pd.to_datetime(weekly["date"])

forecasts = []

# Forecast each site and cement type
for (site, cement), group in weekly.groupby(
    ["site_id", "cement_type"]
):

    group = group.sort_values("date")

    y = group.set_index("date")["consumed_tonnes"]
    y = y.asfreq("W", fill_value=0)

    try:
        model = SARIMAX(
            y,
            order=(1, 1, 1),
            #seasonal_order=(1, 0, 1, 52),
            seasonal_order=(1, 0, 0, 7),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        results = model.fit(disp=False)

        forecast = results.forecast(steps=8)

        for date, value in forecast.items():
            forecasts.append({
                "site_id": site,
                "cement_type": cement,
                "date": date,
                "forecast_tonnes": max(0, value)
            })

    except Exception as e:
        print(f"Skipped {site}, {cement}: {e}")

# Save forecasts
forecast_df = pd.DataFrame(forecasts)

forecast_df.to_csv(
    "reports/eight_week_forecast.csv",
    index=False
)

print("\nEight-week forecasting completed.")
print("Forecast records:", len(forecast_df))
print(forecast_df.head())


####################################
# SEASONAL MODEL COMPARISON

from sklearn.metrics import mean_squared_error
import numpy as np

weekly = pd.read_csv("data/processed/weekly_demand.csv")
weekly["date"] = pd.to_datetime(weekly["date"])

# Use the same site and cement type
group = weekly[
    (weekly["site_id"] == "SITE_001") &
    (weekly["cement_type"] == "CEM_I")
].sort_values("date")

y = group.set_index("date")["consumed_tonnes"]
y = y.asfreq("W")

y = y.fillna(0)

# Chronological 80:20 split
split = int(len(y) * 0.8)
train = y.iloc[:split]
test = y.iloc[split:]

# Compare two SARIMAX models
settings = {
    "SARIMAX_52": (1, 0, 1, 52),
    "SARIMAX_7": (1, 0, 0, 7)
}

for name, seasonal in settings.items():

    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    result = model.fit(disp=False)
    predictions = result.forecast(steps=len(test))

    rmse = np.sqrt(mean_squared_error(test, predictions))

    non_zero = test != 0
    mape = np.mean(
        np.abs(
            (test[non_zero] - predictions[non_zero])
            / test[non_zero]
        )
    ) * 100

    print(f"\n{name}")
    print("RMSE:", round(rmse, 2))
    print("MAPE:", round(mape, 2), "%")