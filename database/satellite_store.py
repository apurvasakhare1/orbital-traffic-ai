import sqlite3
import json

DB_PATH = "database/orbital_traffic.db"

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

conn = sqlite3.connect(DB_PATH)

cursor = conn.cursor()

for sat in satellites:

    cursor.execute("""
    INSERT OR REPLACE INTO satellites (
        norad_id,
        object_name,
        object_id,
        inclination,
        eccentricity,
        mean_motion,
        epoch
    )
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
    (
        sat.get("NORAD_CAT_ID"),
        sat.get("OBJECT_NAME"),
        sat.get("OBJECT_ID"),
        sat.get("INCLINATION"),
        sat.get("ECCENTRICITY"),
        sat.get("MEAN_MOTION"),
        sat.get("EPOCH")
    ))

conn.commit()
conn.close()

print(f"Stored {len(satellites)} satellites.")