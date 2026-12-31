
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"
PREDICTION_FILE = ROOT / "reports" / "seasonal_lst_predictions.csv"

df = pd.read_csv(DATA_FILE)
results = pd.read_csv(PREDICTION_FILE)

# Same season, previous year, for each spatial cell
df = df.sort_values(["cell_id", "year"])

df["same_season_last_year"] = (
    df.groupby(["cell_id", "season"])["LST_mean"].shift(1)
)

# Join the baseline to the existing test predictions
results = results.merge(
    df[["cell_id", "year", "season", "same_season_last_year"]],
    on=["cell_id", "year", "season"],
    how="left"
)

results = results.dropna(subset=["same_season_last_year"])

actual = results["actual_LST"]
rf = results["predicted_LST"]
baseline = results["same_season_last_year"]

def metrics(y, p):
    return (
        mean_absolute_error(y, p),
        np.sqrt(mean_squared_error(y, p)),
        r2_score(y, p)
    )

print("SAME-SEASON PREVIOUS-YEAR BASELINE")
print("Records:", len(results))

for name, predictions in [
    ("Random Forest", rf),
    ("Previous-year seasonal baseline", baseline)
]:
    mae, rmse, r2 = metrics(actual, predictions)

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")

print("\nPER-SEASON RANDOM FOREST PERFORMANCE")

for season, group in results.groupby("season"):
    mae, rmse, r2 = metrics(
        group["actual_LST"],
        group["predicted_LST"]
    )

    print(f"\n{season}")
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")
