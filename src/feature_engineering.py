from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_DIR / "data" / "processed" / "cement_cleaned.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "cement_features.csv"


def create_features(df):
    df = df.copy()

    # Make sure dates are recognised as dates.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "site_id", "cement_type"])

    # Keep each site's and cement type's records in date order.
    df = df.sort_values(["site_id", "cement_type", "date"])

    # Basic calendar features.
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    # Previous demand: use past consumption only.
    groups = df.groupby(["site_id", "cement_type"])["consumed_tonnes"]
    df["consumption_lag_1"] = groups.shift(1)
    df["consumption_lag_7"] = groups.shift(7)

    # Average consumption over the previous 7 records.
    df["consumption_rolling_mean_7"] = groups.transform(
        lambda values: values.shift(1).rolling(window=7, min_periods=1).mean()
    )

    # Keep the existing business/weather variables available to the model.
    # In Daniel's SARIMAX demonstration, planned pour was used as an
    # exogenous (additional input) variable.
    return df


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run data cleaning first."
        )

    data = pd.read_csv(INPUT_FILE)
    featured_data = create_features(data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    featured_data.to_csv(OUTPUT_FILE, index=False)

    print("Feature engineering completed successfully.")
    print("Original shape:", data.shape)
    print("New shape:", featured_data.shape)
    print("Saved to:", OUTPUT_FILE)
    print("New features:")
    print(
        "month, week_of_year, consumption_lag_1, "
        "consumption_lag_7, consumption_rolling_mean_7"
    )


if __name__ == "__main__":
    main()

