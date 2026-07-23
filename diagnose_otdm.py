"""
diagnose_otdm.py
Run this in your project root: python diagnose_otdm.py
This will show exactly what's happening with your real satellite data.
"""
import json
import pandas as pd
import numpy as np

with open("data/active_20260605.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data)

print("=" * 60)
print("STEP 1 — Raw MEAN_MOTION field check")
print("=" * 60)
print("Column dtype:", df["MEAN_MOTION"].dtype)
print("First 10 raw values:")
print(df["MEAN_MOTION"].head(10).tolist())
print()
print("Min:", df["MEAN_MOTION"].min())
print("Max:", df["MEAN_MOTION"].max())
print("Mean:", df["MEAN_MOTION"].mean())
print("Any nulls?:", df["MEAN_MOTION"].isna().sum())
print("Any zeros?:", (df["MEAN_MOTION"] == 0).sum())

print()
print("=" * 60)
print("STEP 2 — After pd.to_numeric + dropna")
print("=" * 60)
mm = pd.to_numeric(df["MEAN_MOTION"], errors="coerce")
print("Rows before:", len(df))
print("Rows after dropna:", mm.dropna().shape[0])
print("Min after coerce:", mm.min())
print("Max after coerce:", mm.max())

print()
print("=" * 60)
print("STEP 3 — Altitude calculation on first 10 valid rows")
print("=" * 60)
MU = 398600.4418
EARTH_RADIUS = 6378

sample = mm.dropna().head(10)
for n in sample:
    n_rad = n * (2 * np.pi) / 86400
    a = (MU / (n_rad ** 2)) ** (1 / 3)
    altitude = a - EARTH_RADIUS
    shell = int(np.floor(altitude / 50) * 50)
    print(f"  mean_motion={n:<12.4f} -> altitude={altitude:<10.2f} -> shell={shell}")

print()
print("=" * 60)
print("STEP 4 — Full dataset altitude distribution")
print("=" * 60)
n_rad_all = mm.dropna() * (2 * np.pi) / 86400
a_all = (MU / (n_rad_all ** 2)) ** (1 / 3)
alt_all = a_all - EARTH_RADIUS
print("Altitude min:", alt_all.min())
print("Altitude max:", alt_all.max())
print("Altitude mean:", alt_all.mean())
print("How many satellites have altitude < 50km?:", (alt_all < 50).sum())
print("How many satellites have altitude between 500-600km?:", ((alt_all >= 500) & (alt_all <= 600)).sum())
print()
print("Altitude value counts by 50km shell (top 10):")
shells = (np.floor(alt_all / 50) * 50).astype(int)
print(shells.value_counts().head(10))