import rasterio
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

files = sorted(
    PROCESSED_DIR.glob("*_features.tif")
)

print("Feature files found:", len(files))

for file in files:

    print("\nYear:", file.stem)

    with rasterio.open(file) as src:

        ndvi = src.read(1)
        ndbi = src.read(2)
        lst = src.read(3)

        for name, data in [
            ("NDVI", ndvi),
            ("NDBI", ndbi),
            ("LST", lst)
        ]:

            valid = (
                (data != -9999) &
                np.isfinite(data)
            )

            values = data[valid]

            if values.size == 0:
                print(name, "No valid pixels!")
                continue

            print(
                name,
                "Min:", round(float(values.min()), 3),
                "Max:", round(float(values.max()), 3),
                "Mean:", round(float(values.mean()), 3)
            )