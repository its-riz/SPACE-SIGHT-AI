
import rasterio
import numpy as np
from pathlib import Path

folder = Path("data/processed")
files = sorted(folder.glob("*.tif"))

reference = None

print("TOTAL RASTERS:", len(files))

for file in files:

    with rasterio.open(file) as src:

        if reference is None:
            reference = {
                "width": src.width,
                "height": src.height,
                "crs": src.crs,
                "transform": src.transform
            }

        aligned = (
            src.width == reference["width"]
            and src.height == reference["height"]
            and src.crs == reference["crs"]
            and src.transform == reference["transform"]
        )

        print("\n" + "=" * 55)
        year = file.stem.split("_")[-2]
        print("YEAR:", year)
        print("Aligned with reference:", aligned)

        for band in range(1, 4):

            data = src.read(band, masked=True)

            valid = (
                ~np.ma.getmaskarray(data)
                & np.isfinite(data.filled(np.nan))
            )

            values = data.data[valid]

            print(f"\n{src.descriptions[band - 1]}")

            print("Valid pixels:", len(values))

            if len(values) > 0:
                print("Minimum:", values.min())
                print("Maximum:", values.max())
                print("Mean:", values.mean())

print("\n========== CHECK COMPLETE ==========")
