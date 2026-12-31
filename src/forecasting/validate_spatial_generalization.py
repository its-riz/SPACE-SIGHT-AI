
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"

df = pd.read_csv(DATA_FILE)

season_order = {
    "Winter": 1,
    "Pre-monsoon": 2,
    "Monsoon": 3,
    "Post-monsoon": 4
}

df["season_order"] = df["season"].map(season_order)

df = df.sort_values(
    ["cell_id", "year", "season_order"]
).reset_index(drop=True)

historical_columns = [
    "NDVI_mean",
    "NDBI_mean",
    "LST_mean",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR"
]

for column in historical_columns:
    df[f"previous_{column}"] = (
        df.groupby("cell_id")[column].shift(1)
    )

season_dummies = pd.get_dummies(
    df["season"],
    prefix="target_season",
    dtype=int
)

df = pd.concat([df, season_dummies], axis=1)

feature_columns = (
    [f"previous_{c}" for c in historical_columns]
    + ["latitude", "longitude"]
    + list(season_dummies.columns)
)

df = df.dropna(
    subset=feature_columns + ["LST_mean"]
).copy()

# Hold out complete spatial cells.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        groups=df["cell_id"]
    )
)

train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

X_train = train_df[feature_columns]
y_train = train_df["LST_mean"]

X_test = test_df[feature_columns]
y_test = test_df["LST_mean"]

print("Training spatial cells:", train_df["cell_id"].nunique())
print("Testing spatial cells:", test_df["cell_id"].nunique())

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

baseline = test_df["previous_LST_mean"].values


def evaluate(actual, predicted):

    return (
        mean_absolute_error(actual, predicted),
        np.sqrt(mean_squared_error(actual, predicted)),
        r2_score(actual, predicted)
    )


print("\nSPATIAL HOLDOUT PERFORMANCE")

for name, predicted in [
    ("Random Forest", predictions),
    ("Previous-season baseline", baseline)
]:

    mae, rmse, r2 = evaluate(y_test, predicted)

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")


print("\nPER-SEASON SPATIAL PERFORMANCE")

test_results = test_df[
    ["cell_id", "year", "season"]
].copy()

test_results["actual"] = y_test.values
test_results["predicted"] = predictions

for season, group in test_results.groupby("season"):

    mae, rmse, r2 = evaluate(
        group["actual"],
        group["predicted"]
    )

    print(f"\n{season}")
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")
