
import rasterio
from pathlib import Path

folder = Path("data/raw/SPACE_SIGHT_AI_Landsat")

for file in sorted(folder.glob("*.tif")):

    print("\nFILE:", file.name)

    with rasterio.open(file) as src:

        tags = src.tags()

        print("General metadata:")

        for key, value in tags.items():
            print(f"{key}: {value}")

        for band in range(1, src.count + 1):
            band_tags = src.tags(band)

            if band_tags:
                print(f"\nBand {band} metadata:")
                for key, value in band_tags.items():
                    print(f"{key}: {value}")
