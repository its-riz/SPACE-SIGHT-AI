import rasterio
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw" / "SPACE_SIGHT_AI_LANDSAT"

tif_files = sorted(
    RAW_DIR.glob("chandigarh_landsat_*.tif")
)

print("Total TIFF files:", len(tif_files))

for file in tif_files:

    print("\nFile:", file.name)

    with rasterio.open(file) as src:

        print("Width:", src.width)
        print("Height:", src.height)
        print("Bands:", src.count)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("Bounds:", src.bounds)
        print("NoData:", src.nodata)

        for band in range(1, src.count + 1):

            values = src.read(band, masked=True)

            print(
                f"Band {band}:",
                "Min =", values.min(),
                "Max =", values.max()
            )