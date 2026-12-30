
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load saved predictions
df = pd.read_csv("reports/random_forest_predictions.csv")

actual = df["Actual_LST"]
predicted = df["Predicted_LST"]

residuals = actual - predicted

# Plot 1: Actual vs Predicted
plt.figure(figsize=(8, 6))

plt.scatter(actual, predicted, alpha=0.3)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual LST (°C)")
plt.ylabel("Predicted LST (°C)")
plt.title("SPACE SIGHT AI - Actual vs Predicted LST")

plt.tight_layout()
plt.savefig("reports/actual_vs_predicted.png", dpi=300)
plt.show()

# Plot 2: Residuals
plt.figure(figsize=(8, 6))

plt.scatter(predicted, residuals, alpha=0.3)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted LST (°C)")
plt.ylabel("Residual (°C)")
plt.title("SPACE SIGHT AI - Residual Analysis")

plt.tight_layout()
plt.savefig("reports/residual_analysis.png", dpi=300)
plt.show()

print("Evaluation plots saved successfully!")
