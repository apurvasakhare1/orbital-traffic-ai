import sqlite3

conn = sqlite3.connect("database/orbital_traffic.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS satellites (
    norad_id INTEGER PRIMARY KEY,
    object_name TEXT,
    object_id TEXT,
    inclination REAL,
    eccentricity REAL,
    mean_motion REAL,
    epoch TEXT,
    tle_line1 TEXT,
    tle_line2 TEXT
)
""")

conn.commit()
conn.close()

print("Database created successfully.")