
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "reports" / "seasonal_lst_predictions.csv"

df = pd.read_csv(FILE)

df["absolute_error"] = (
    df["actual_LST"] - df["predicted_LST"]
).abs()

df["squared_error"] = (
    df["actual_LST"] - df["predicted_LST"]
) ** 2

print("\nERROR BY YEAR")
print(
    df.groupby("year").agg(
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean()))
    ).round(3)
)

print("\nERROR BY SEASON AND YEAR")
print(
    df.groupby(["year", "season"]).agg(
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean()))
    ).round(3)
)

print("\nLARGEST ERROR LOCATIONS")

df["error"] = df["actual_LST"] - df["predicted_LST"]

print(
    df.nlargest(15, "absolute_error")[
        ["cell_id", "year", "season",
         "actual_LST", "predicted_LST", "error"]
    ].to_string(index=False)
)
