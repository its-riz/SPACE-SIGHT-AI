import rasterio
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw" / "SPACE_SIGHT_AI_Landsat"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tif_files = sorted(
    RAW_DIR.glob("chandigarh_landsat_*.tif")
)

if not tif_files:
    raise FileNotFoundError(
        "No Chandigarh Landsat TIFF files found."
    )

for file in tif_files:

    print("\nProcessing:", file.name)

    with rasterio.open(file) as src:

        if src.count != 4:
            raise ValueError(
                f"{file.name} has {src.count} bands. "
                "Expected exactly 4."
            )

        red = src.read(1).astype("float32")
        nir = src.read(2).astype("float32")
        swir = src.read(3).astype("float32")
        lst = src.read(4).astype("float32")

        # Check valid pixels
        valid = (
            (src.read_masks(1) > 0) &
            (src.read_masks(2) > 0) &
            (src.read_masks(3) > 0) &
            (src.read_masks(4) > 0) &
            np.isfinite(red) &
            np.isfinite(nir) &
            np.isfinite(swir) &
            np.isfinite(lst)
        )

        # NDVI
        ndvi = np.full(red.shape, -9999, dtype="float32")

        ndvi_valid = valid & (np.abs(nir + red) > 1e-6)

        np.divide(
            nir - red,
            nir + red,
            out=ndvi,
            where=ndvi_valid
        )

        # NDBI
        ndbi = np.full(red.shape, -9999, dtype="float32")

        ndbi_valid = valid & (np.abs(swir + nir) > 1e-6)

        np.divide(
            swir - nir,
            swir + nir,
            out=ndbi,
            where=ndbi_valid
        )

        # LST
        lst_output = np.where(
            valid,
            lst,
            -9999
        ).astype("float32")

        # Prepare output metadata
        profile = src.profile.copy()

        profile.update(
            count=3,
            dtype="float32",
            nodata=-9999,
            compress="deflate"
        )

        output_file = (
            OUTPUT_DIR /
            f"{file.stem}_features.tif"
        )

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            dst.write(ndvi, 1)
            dst.write(ndbi, 2)
            dst.write(lst_output, 3)

            dst.set_band_description(1, "NDVI")
            dst.set_band_description(2, "NDBI")
            dst.set_band_description(3, "LST_C")

    print("Saved:", output_file.name)

print("\nAll satellite features generated!")