import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
REPORTS = BASE / "reports"

REPORTS.mkdir(exist_ok=True)

years = [2015, 2020, 2025]
features = ["NDVI", "NDBI", "LST"]

fig, axes = plt.subplots(3, 3, figsize=(15, 13))

for col, year in enumerate(years):

    file = DATA / f"chandigarh_landsat_{year}_features.tif"

    with rasterio.open(file) as src:

        for row, feature in enumerate(features):

            data = src.read(row + 1).astype(float)
            data[data == -9999] = np.nan

            ax = axes[row, col]

            if feature == "LST":
                image = ax.imshow(data, cmap="inferno")
            elif feature == "NDVI":
                image = ax.imshow(data, cmap="YlGn")
            else:
                image = ax.imshow(data, cmap="coolwarm")

            ax.set_title(f"{feature} — {year}")
            ax.axis("off")

            fig.colorbar(image, ax=ax, fraction=0.046)

plt.tight_layout()

output = REPORTS / "spatial_comparison.png"
plt.savefig(output, dpi=250)
plt.show()

print("Spatial comparison saved:", output)