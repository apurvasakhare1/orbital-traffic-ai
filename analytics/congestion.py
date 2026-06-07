import json
import pandas as pd

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

df = pd.DataFrame(satellites)

bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 180]

df["INC_BAND"] = pd.cut(df["INCLINATION"], bins)

congestion = (
    df["INC_BAND"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\n=== ORBITAL CONGESTION RANKING ===\n")

for rank, (band, count) in enumerate(congestion.items(), start=1):
    print(f"{rank}. {band} -> {count} satellites")