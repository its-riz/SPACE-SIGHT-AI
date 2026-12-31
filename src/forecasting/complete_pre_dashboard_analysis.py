
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path


# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"

MODEL_FILE = ROOT / "models" / "seasonal_lst_random_forest.joblib"

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


# =====================================================
# 2. LOAD DATA
# =====================================================

df = pd.read_csv(DATA_FILE)

season_order = {
    "Winter": 0,
    "Pre-monsoon": 1,
    "Monsoon": 2,
    "Post-monsoon": 3
}

df["season_order"] = df["season"].map(season_order)

df = df.sort_values(
    ["cell_id", "year", "season_order"]
).reset_index(drop=True)

print("Dataset loaded:", df.shape)


# =====================================================
# 3. ENVIRONMENTAL STRESS INDICATORS
# =====================================================

# Compare each cell with its historical conditions
# for the same season.

group_columns = ["cell_id", "season"]

df["NDVI_historical_median"] = (
    df.groupby(group_columns)["NDVI_mean"].transform("median")
)

df["NDVI_historical_std"] = (
    df.groupby(group_columns)["NDVI_mean"].transform("std")
)

df["LST_historical_median"] = (
    df.groupby(group_columns)["LST_mean"].transform("median")
)

df["LST_historical_std"] = (
    df.groupby(group_columns)["LST_mean"].transform("std")
)

# Avoid division by zero
ndvi_std = df["NDVI_historical_std"].replace(0, np.nan)
lst_std = df["LST_historical_std"].replace(0, np.nan)

# Positive values indicate conditions worse than
# the cell's historical seasonal reference.

df["vegetation_stress"] = (
    (df["NDVI_historical_median"] - df["NDVI_mean"])
    / ndvi_std
).clip(lower=0).fillna(0)

df["thermal_stress"] = (
    (df["LST_mean"] - df["LST_historical_median"])
    / lst_std
).clip(lower=0).fillna(0)

# Equal-weight combined indicator
df["environmental_stress_index"] = (
    df["vegetation_stress"] + df["thermal_stress"]
) / 2

# Relative categories based on the distribution
# of the calculated historical stress scores.

q50 = df["environmental_stress_index"].quantile(0.50)
q75 = df["environmental_stress_index"].quantile(0.75)
q90 = df["environmental_stress_index"].quantile(0.90)

df["stress_category"] = pd.cut(
    df["environmental_stress_index"],
    bins=[-np.inf, q50, q75, q90, np.inf],
    labels=["Low", "Moderate", "High", "Very High"],
    include_lowest=True
)

stress_columns = [
    "NDVI_historical_median",
    "LST_historical_median",
    "vegetation_stress",
    "thermal_stress",
    "environmental_stress_index",
    "stress_category"
]

df.to_csv(
    REPORTS / "environmental_stress_dataset.csv",
    index=False
)

print("\n===== ENVIRONMENTAL STRESS =====")
print("Vegetation stress mean:",
      round(df["vegetation_stress"].mean(), 4))

print("Thermal stress mean:",
      round(df["thermal_stress"].mean(), 4))

print("Combined stress mean:",
      round(df["environmental_stress_index"].mean(), 4))

print("\nStress category distribution:")
print(df["stress_category"].value_counts())


# =====================================================
# 4. HISTORICAL STRESS SUMMARY
# =====================================================

historical_summary = (
    df.groupby(["year", "season"], observed=True)
    .agg(
        Mean_NDVI=("NDVI_mean", "mean"),
        Mean_LST=("LST_mean", "mean"),
        Mean_Vegetation_Stress=("vegetation_stress", "mean"),
        Mean_Thermal_Stress=("thermal_stress", "mean"),
        Mean_Environmental_Stress=(
            "environmental_stress_index", "mean"
        ),
        High_Stress_Cells=(
            "stress_category",
            lambda x: x.isin(["High", "Very High"]).sum()
        ),
        Total_Cells=("cell_id", "nunique")
    )
    .reset_index()
)

historical_summary.to_csv(
    REPORTS / "historical_environmental_stress_summary.csv",
    index=False
)

print("\n===== HISTORICAL STRESS BY YEAR AND SEASON =====")
print(historical_summary.round(4).to_string(index=False))


# =====================================================
# 5. FIND AREAS WITH REPEATED HIGH STRESS
# =====================================================

cell_stress = (
    df.groupby(["cell_id", "latitude", "longitude"])
    .agg(
        Average_Stress=("environmental_stress_index", "mean"),
        Average_Vegetation_Stress=("vegetation_stress", "mean"),
        Average_Thermal_Stress=("thermal_stress", "mean"),
        High_Stress_Observations=(
            "stress_category",
            lambda x: x.isin(["High", "Very High"]).sum()
        ),
        Observations=("year", "count")
    )
    .reset_index()
)

cell_stress["High_Stress_Percentage"] = (
    cell_stress["High_Stress_Observations"]
    / cell_stress["Observations"]
    * 100
)

cell_stress = cell_stress.sort_values(
    "Average_Stress",
    ascending=False
)

cell_stress.to_csv(
    REPORTS / "historical_spatial_stress.csv",
    index=False
)

print("\n===== 15 CELLS WITH HIGHEST HISTORICAL STRESS =====")
print(cell_stress.head(15).round(4).to_string(index=False))


# =====================================================
# 6. LATEST OBSERVED SEASON STRESS MAP
# =====================================================

latest_year = int(df["year"].max())

latest_season = (
    df[df["year"] == latest_year]
    .sort_values("season_order")
    ["season"]
    .iloc[-1]
)

latest = df[
    (df["year"] == latest_year)
    & (df["season"] == latest_season)
].copy()

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    latest["longitude"],
    latest["latitude"],
    c=latest["environmental_stress_index"],
    cmap="YlOrRd",
    s=12
)

plt.colorbar(
    scatter,
    label="Environmental Stress Index"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title(
    f"Observed Environmental Stress: "
    f"{latest_season} {latest_year}"
)

plt.tight_layout()

plt.savefig(
    REPORTS / "latest_environmental_stress_map.png",
    dpi=300
)

plt.close()


# =====================================================
# 7. HISTORICAL STRESS TREND
# =====================================================

yearly_stress = (
    df.groupby("year")
    .agg(
        Vegetation_Stress=("vegetation_stress", "mean"),
        Thermal_Stress=("thermal_stress", "mean"),
        Environmental_Stress=(
            "environmental_stress_index", "mean"
        )
    )
    .reset_index()
)

yearly_stress.to_csv(
    REPORTS / "yearly_environmental_stress_trend.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.plot(
    yearly_stress["year"],
    yearly_stress["Vegetation_Stress"],
    marker="o",
    label="Vegetation stress"
)

plt.plot(
    yearly_stress["year"],
    yearly_stress["Thermal_Stress"],
    marker="o",
    label="Thermal stress"
)

plt.plot(
    yearly_stress["year"],
    yearly_stress["Environmental_Stress"],
    marker="o",
    label="Combined stress"
)

plt.xlabel("Year")
plt.ylabel("Mean stress indicator")
plt.title("Historical Environmental Stress Trends")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORTS / "historical_environmental_stress_trend.png",
    dpi=300
)

plt.close()


# =====================================================
# 8. GENERATE NEXT-SEASON LST PREDICTIONS
# =====================================================

artifact = joblib.load(MODEL_FILE)

model = artifact["model"]
feature_columns = artifact["feature_columns"]

# Get the latest available observation for each cell.
latest_cell_data = (
    df.sort_values(["year", "season_order"])
    .groupby("cell_id")
    .tail(1)
    .copy()
)

# Determine the season following the latest observation.
last_year = int(df["year"].max())

last_season = (
    df[df["year"] == last_year]
    .sort_values("season_order")
    ["season"]
    .iloc[-1]
)

next_season_index = (
    season_order[last_season] + 1
) % 4

next_season = list(season_order.keys())[
    next_season_index
]

next_year = last_year

if next_season_index == 0:
    next_year += 1

# Model inputs use the latest observed season as
# previous-season information.

prediction_input = pd.DataFrame(index=latest_cell_data.index)

lag_columns = [
    "NDVI_mean",
    "NDBI_mean",
    "LST_mean",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR"
]

for column in lag_columns:
    prediction_input[f"previous_{column}"] = (
        latest_cell_data[column]
    )

prediction_input["latitude"] = latest_cell_data["latitude"]
prediction_input["longitude"] = latest_cell_data["longitude"]

# Set the target season indicator.
for column in feature_columns:
    if column.startswith("target_season_"):
        prediction_input[column] = int(
            column == f"target_season_{next_season}"
        )

# Match the exact training feature order.
for column in feature_columns:
    if column not in prediction_input.columns:
        prediction_input[column] = 0

prediction_input = prediction_input[feature_columns]

predicted_lst = model.predict(prediction_input)

future_predictions = latest_cell_data[
    ["cell_id", "latitude", "longitude"]
].copy()

future_predictions["prediction_year"] = next_year
future_predictions["prediction_season"] = next_season

future_predictions["previous_observed_LST"] = (
    latest_cell_data["LST_mean"].values
)

future_predictions["predicted_LST"] = predicted_lst

future_predictions["prediction_type"] = (
    "Model estimate - not observed satellite measurement"
)

future_predictions.to_csv(
    REPORTS / "next_season_lst_predictions.csv",
    index=False
)

print("\n===== NEXT-SEASON PREDICTIONS =====")
print("Prediction season:", next_season, next_year)
print("Predicted cells:", len(future_predictions))
print(
    "Mean predicted LST:",
    round(future_predictions["predicted_LST"].mean(), 4)
)

print(
    "Minimum predicted LST:",
    round(future_predictions["predicted_LST"].min(), 4)
)

print(
    "Maximum predicted LST:",
    round(future_predictions["predicted_LST"].max(), 4)
)


# =====================================================
# 9. NEXT-SEASON PREDICTION MAP
# =====================================================

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    future_predictions["longitude"],
    future_predictions["latitude"],
    c=future_predictions["predicted_LST"],
    cmap="inferno",
    s=12
)

plt.colorbar(
    scatter,
    label="Predicted LST (°C)"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    f"MODEL ESTIMATE: Predicted LST "
    f"{next_season} {next_year}"
)

plt.tight_layout()

plt.savefig(
    REPORTS / "next_season_predicted_lst_map.png",
    dpi=300
)

plt.close()


# =====================================================
# 10. FINAL OUTPUT SUMMARY
# =====================================================

print("\n===== PRE-DASHBOARD ANALYSIS COMPLETED =====")

print("\nFiles generated:")
print("1. environmental_stress_dataset.csv")
print("2. historical_environmental_stress_summary.csv")
print("3. historical_spatial_stress.csv")
print("4. yearly_environmental_stress_trend.csv")
print("5. next_season_lst_predictions.csv")
print("6. latest_environmental_stress_map.png")
print("7. historical_environmental_stress_trend.png")
print("8. next_season_predicted_lst_map.png")

print("\nAll outputs saved in:", REPORTS)
