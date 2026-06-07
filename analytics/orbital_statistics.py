import json
import pandas as pd

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

df = pd.DataFrame(satellites)

print("\nTotal Satellites:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nInclination Statistics:")
print(df["INCLINATION"].describe())

print("\nMean Motion Statistics:")
print(df["MEAN_MOTION"].describe())


# -------------------------------
# Inclination Band Analysis
# -------------------------------

print("\nTop Inclination Bands:")

bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 180]

df["INC_BAND"] = pd.cut(df["INCLINATION"], bins)

print(df["INC_BAND"].value_counts().sort_index())