import json
import pandas as pd
import matplotlib.pyplot as plt

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

df = pd.DataFrame(satellites)

# Inclination Distribution
plt.figure(figsize=(10, 5))
plt.hist(df["INCLINATION"], bins=50)
plt.title("Satellite Inclination Distribution")
plt.xlabel("Inclination (degrees)")
plt.ylabel("Number of Satellites")
plt.show()

# Mean Motion Distribution
plt.figure(figsize=(10, 5))
plt.hist(df["MEAN_MOTION"], bins=50)
plt.title("Satellite Mean Motion Distribution")
plt.xlabel("Mean Motion (rev/day)")
plt.ylabel("Number of Satellites")
plt.show()