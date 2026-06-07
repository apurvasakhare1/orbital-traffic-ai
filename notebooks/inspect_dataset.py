import json

print("Script started")

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

print("Total Satellites:", len(satellites))

print("\nKeys:")
print(list(satellites[0].keys()))

print("\nFirst Satellite:")
print(satellites[0])

print("Script finished")