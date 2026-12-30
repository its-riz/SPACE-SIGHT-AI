
import rasterio
from pathlib import Path

folder = Path("data/processed")

files = sorted(folder.glob("*.tif"))

for file in files:

    print("\n" + "=" * 50)
    print("FILE:", file.name)

    with rasterio.open(file) as src:

        print("Width:", src.width)
        print("Height:", src.height)
        print("Number of bands:", src.count)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("NoData:", src.nodata)

        print("\nBand information:")

        for band in range(1, src.count + 1):

            print(
                f"Band {band}:",
                src.descriptions[band - 1],
                "| Data type:",
                src.dtypes[band - 1]
            )
