import pandas as pd

df = pd.read_csv(
    "reports/seasonal_raster_validation.csv"
)

for band in ["NDVI", "NDBI", "LST_C"]:
    col = f"{band}_coverage"

    print(f"\n{band} coverage")
    print("Minimum:", df[col].min(), "%")
    print("Median:", df[col].median(), "%")
    print("Maximum:", df[col].max(), "%")

print("\n10 lowest coverage composites:")
print(
    df.nsmallest(10, "NDVI_coverage")[
        ["year", "season", "NDVI_coverage",
         "NDBI_coverage", "LST_C_coverage"]
    ].to_string(index=False)
)