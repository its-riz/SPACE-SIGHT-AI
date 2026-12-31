
import pandas as pd
from pathlib import Path

# Load daily NASA POWER data
input_path = Path("data/raw/nasa_power_daily.csv")
df = pd.read_csv(input_path)

df["date"] = pd.to_datetime(df["date"])

# Extract year and month
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Define seasons
def assign_season(month):
    if month in [1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Pre-monsoon"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    else:
        return "Post-monsoon"

df["season"] = df["month"].apply(assign_season)

# Aggregate weather observations
seasonal = (
    df.groupby(["year", "season"])
    .agg(
        T2M=("T2M", "mean"),
        T2M_MAX=("T2M_MAX", "mean"),
        T2M_MIN=("T2M_MIN", "mean"),
        RH2M=("RH2M", "mean"),
        PRECTOTCORR=("PRECTOTCORR", "sum"),
        observed_days=("date", "count")
    )
    .reset_index()
)

# Save without modifying the original dataset
output_path = Path("data/processed/seasonal_weather_2015_2025.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

seasonal.to_csv(output_path, index=False)

print("Seasonal weather dataset created!")
print("Shape:", seasonal.shape)
print(seasonal.head(8))
print("Saved to:", output_path)
