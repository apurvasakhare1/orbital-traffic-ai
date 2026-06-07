import json
import pandas as pd

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

df = pd.DataFrame(satellites)

bins = [0,10,20,30,40,50,60,70,80,90,100,110,120,180]

df["INC_BAND"] = pd.cut(df["INCLINATION"], bins)

counts = df["INC_BAND"].value_counts()

total = len(df)

print("\n=== ORBITAL CONGESTION INDEX (OCI) ===\n")

for band, count in counts.items():
    oci = (count / total) * 100

    print(
        f"{band} | "
        f"Satellites={count} | "
        f"OCI={oci:.2f}%"
    )