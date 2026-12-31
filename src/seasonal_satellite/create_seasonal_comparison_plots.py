import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"
OUTPUT_DIR = ROOT / "reports"

# Load data
df = pd.read_csv(DATA_FILE)

season_order = [
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon"
]

# Calculate city-wide seasonal averages
summary = (
    df.groupby(["year", "season"])[
        ["NDVI_mean", "LST_mean"]
    ]
    .mean()
    .reset_index()
)

summary["season"] = pd.Categorical(
    summary["season"],
    categories=season_order,
    ordered=True
)

summary = summary.sort_values(["year", "season"])

# Plot NDVI
plt.figure(figsize=(12, 6))

for season in season_order:
    data = summary[summary["season"] == season]

    plt.plot(
        data["year"],
        data["NDVI_mean"],
        marker="o",
        label=season
    )

plt.title("Seasonal Vegetation Condition in Chandigarh (2015–2025)")
plt.xlabel("Year")
plt.ylabel("Mean NDVI")
plt.xticks(range(2015, 2026))
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "seasonal_ndvi_comparison.png",
    dpi=300
)

plt.close()

# Plot LST
plt.figure(figsize=(12, 6))

for season in season_order:
    data = summary[summary["season"] == season]

    plt.plot(
        data["year"],
        data["LST_mean"],
        marker="o",
        label=season
    )

plt.title("Seasonal Land Surface Temperature in Chandigarh (2015–2025)")
plt.xlabel("Year")
plt.ylabel("Mean LST (°C)")
plt.xticks(range(2015, 2026))
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "seasonal_lst_comparison.png",
    dpi=300
)

plt.close()

print("Seasonal comparison charts generated successfully!")
print("Saved:")
print(OUTPUT_DIR / "seasonal_ndvi_comparison.png")
print(OUTPUT_DIR / "seasonal_lst_comparison.png")