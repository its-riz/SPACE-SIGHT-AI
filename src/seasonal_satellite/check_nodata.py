import rasterio
import numpy as np
import pandas as pd
from pathlib import Path

folder = Path("data/raw/seasonal_satellite")
output_file = Path("reports/seasonal_nodata_validation.csv")

records = []

for path in sorted(folder.glob("*_features.tif")):

    with rasterio.open(path) as src:

        for band_number, band_name in enumerate(
            ["NDVI", "NDBI", "LST_C"], start=1
        ):

            data = src.read(band_number)

            nan_count = np.isnan(data).sum()
            inf_count = np.isinf(data).sum()
            valid_count = np.isfinite(data).sum()

            finite_values = data[np.isfinite(data)]

            records.append({
                "file": path.name,
                "band": band_name,
                "total_pixels": data.size,
                "valid_pixels": valid_count,
                "nan_pixels": nan_count,
                "infinite_pixels": inf_count,
                "valid_percentage": round(
                    valid_count / data.size * 100, 3
                ),
                "minimum": (
                    float(finite_values.min())
                    if valid_count else np.nan
                ),
                "maximum": (
                    float(finite_values.max())
                    if valid_count else np.nan
                )
            })

df = pd.DataFrame(records)

output_file.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

print(df.to_string(index=False))

print("\n===== OVERALL VALIDATION =====")
print("Total band records:", len(df))
print("Total NaN pixels:", df["nan_pixels"].sum())
print("Total infinite pixels:", df["infinite_pixels"].sum())
print("Lowest valid coverage:", df["valid_percentage"].min(), "%")
print("Highest valid coverage:", df["valid_percentage"].max(), "%")

print("\nSaved:", output_file)
