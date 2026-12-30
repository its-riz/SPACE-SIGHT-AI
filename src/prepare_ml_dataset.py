import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

REPORTS = BASE / "reports"
DATA = BASE / "data" / "processed"

satellite = pd.read_csv(
    REPORTS / "historical_environmental_analysis.csv"
)

weather = pd.read_csv(
    DATA / "nasa_power_cleaned.csv"
)

weather["date"] = pd.to_datetime(weather["date"])

weather["year"] = weather["date"].dt.year

annual_weather = (
    weather.groupby("year")
    .agg({
        "T2M": "mean",
        "RH2M": "mean",
        "PRECTOTCORR": "mean"
    })
    .reset_index()
)

dataset = pd.merge(
    satellite,
    annual_weather,
    on="year",
    how="inner"
)

dataset = dataset.dropna()

output = REPORTS / "ml_dataset.csv"

dataset.to_csv(output, index=False)

print("ML dataset created!")
print("Shape:", dataset.shape)
print("\nColumns:")
print(dataset.columns.tolist())

print("\nDataset:")
print(dataset.round(3).to_string(index=False))

print("\nSaved:", output)