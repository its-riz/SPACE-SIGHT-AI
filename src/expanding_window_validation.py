
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "reports" / "spatial_ml_dataset.csv"

df = pd.read_csv(DATA_PATH)

features = [
    "NDVI_mean",
    "NDBI_mean",
    "T2M",
    "RH2M",
    "PRECTOTCORR"
]

target = "LST_mean"

results = []

# Expanding-window validation
for test_year in range(2020, 2026):

    train_data = df[df["year"] < test_year]
    test_data = df[df["year"] == test_year]

    X_train = train_data[features]
    y_train = train_data[target]

    X_test = test_data[features]
    y_test = test_data[target]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))

    results.append({
        "Training Period": f"2015-{test_year - 1}",
        "Testing Year": test_year,
        "Training R2": train_r2,
        "Testing R2": test_r2,
        "Testing MAE": test_mae,
        "Testing RMSE": test_rmse
    })

    print(f"\nTesting Year: {test_year}")
    print(f"Training Period: 2015-{test_year - 1}")
    print(f"Training R2: {train_r2:.4f}")
    print(f"Testing R2: {test_r2:.4f}")
    print(f"Testing MAE: {test_mae:.4f} °C")
    print(f"Testing RMSE: {test_rmse:.4f} °C")

# Save results
results_df = pd.DataFrame(results)

output_path = PROJECT_DIR / "reports" / "expanding_window_results.csv"
results_df.to_csv(output_path, index=False)

print("\n===== FINAL RESULTS =====")
print(results_df.to_string(index=False))
print(f"\nResults saved to: {output_path}")
