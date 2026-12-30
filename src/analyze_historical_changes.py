import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*_features.tif"))

records = []

for file in files:

    year = int(file.stem.split("_")[2])

    print(f"Analyzing {year}...")

    with rasterio.open(file) as src:

        ndvi = src.read(1)
        ndbi = src.read(2)
        lst = src.read(3)

        def get_statistics(data):

            valid = (
                (data != -9999) &
                np.isfinite(data)
            )

            values = data[valid]

            if values.size == 0:
                return np.nan, np.nan

            return (
                float(np.mean(values)),
                float(np.median(values))
            )

        ndvi_mean, ndvi_median = get_statistics(ndvi)
        ndbi_mean, ndbi_median = get_statistics(ndbi)
        lst_mean, lst_median = get_statistics(lst)

        records.append({
            "year": year,
            "NDVI_mean": ndvi_mean,
            "NDVI_median": ndvi_median,
            "NDBI_mean": ndbi_mean,
            "NDBI_median": ndbi_median,
            "LST_mean": lst_mean,
            "LST_median": lst_median
        })

df = pd.DataFrame(records)

df = df.sort_values("year")

output_file = REPORT_DIR / "historical_environmental_analysis.csv"

df.to_csv(output_file, index=False)

print("\nHISTORICAL ANALYSIS")
print(df.round(3))

print("\nSaved:", output_file)


# Plot historical trends

features = [
    ("NDVI_mean", "Average NDVI", "Vegetation trend"),
    ("NDBI_mean", "Average NDBI", "Built-up indicator trend"),
    ("LST_mean", "Average LST (°C)", "Land-surface temperature trend")
]

for column, ylabel, title in features:

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["year"],
        df[column],
        marker="o"
    )

    plt.title(title)
    plt.xlabel("Year")
    plt.ylabel(ylabel)

    plt.xticks(df["year"], rotation=45)

    plt.grid(True)
    plt.tight_layout()

    graph_file = REPORT_DIR / f"{column}_trend.png"

    plt.savefig(graph_file, dpi=300)

    plt.show()

    print("Graph saved:", graph_file)

print("\nHistorical analysis completed!")