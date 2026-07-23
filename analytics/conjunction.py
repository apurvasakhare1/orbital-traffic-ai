"""
conjunction.py
Stage 4 — Conjunction Assessment (Methodology_Complete.docx)

SGP4 propagation → KD-Tree spatial search → 24-hour scan → risk labelling
Handles CelesTrak GP JSON format (OMM fields, no TLE_LINE1/TLE_LINE2).
"""

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from datetime import datetime, timezone, timedelta
from sgp4.api import Satrec, jday
from sgp4 import omm

THRESHOLD_KM   = 50.0
# Updated risk thresholds: TLE positional uncertainty of 1-3 km makes sub-1 km thresholds unreliable.
# These broader thresholds align with ESA conjunction screening standards and Sakthi et al. (2023).
HIGH_RISK_KM   = 5.0
MEDIUM_RISK_KM = 25.0


def _risk_label(dist_km):
    if dist_km < HIGH_RISK_KM:
        return "High"
    elif dist_km < MEDIUM_RISK_KM:
        return "Medium"
    return "Low"


def _build_satrec_list(df):
    """
    Build sgp4 Satrec objects from CelesTrak GP JSON (OMM format).
    No TLE strings needed — uses raw orbital elements directly.
    """
    records = []
    for _, row in df.iterrows():
        try:
            sat_obj = Satrec()
            omm.initialize(sat_obj, row.to_dict())
            records.append({
                "norad_id": int(row["NORAD_CAT_ID"]),
                "name":     str(row["OBJECT_NAME"]).strip(),
                "sat_obj":  sat_obj,
            })
        except Exception:
            continue
    return records


def _propagate_all(records, dt):
    jd, fr = jday(
        dt.year, dt.month, dt.day,
        dt.hour, dt.minute,
        dt.second + dt.microsecond / 1e6
    )
    xyz_list, vel_list, idx_list = [], [], []
    for i, rec in enumerate(records):
        try:
            e, r, v = rec["sat_obj"].sgp4(jd, fr)
            if e == 0 and r is not None and not any(np.isnan(r)):
                xyz_list.append(r)
                vel_list.append(v)
                idx_list.append(i)
        except Exception:
            continue
    if not xyz_list:
        return None, None, []
    return np.array(xyz_list), np.array(vel_list), idx_list


def find_conjunctions(
    satellite_df,
    threshold_km=THRESHOLD_KM,
    scan_hours=24,
    step_seconds=60,
    limit=500,
    leo_only=True,
    start_time=None,
):
    if start_time is None:
        start_time = datetime.now(timezone.utc)

    df = satellite_df.copy()

    if leo_only and "MEAN_MOTION" in df.columns:
        MU = 398600.4418
        mm = pd.to_numeric(df["MEAN_MOTION"], errors="coerce").fillna(0)
        n_rad = mm * (2 * np.pi) / 86400
        n_rad = n_rad.replace(0, np.nan)
        alt = ((MU / (n_rad ** 2)) ** (1 / 3)) - 6378
        df = df[(alt >= 160) & (alt <= 2000)].reset_index(drop=True)

    if limit and len(df) > limit:
        df = df.head(limit)

    print(f"[conjunction] Scanning {len(df)} satellites | "
          f"{scan_hours}h window | {step_seconds}s steps | "
          f"threshold={threshold_km}km")

    records = _build_satrec_list(df)
    print(f"[conjunction] Valid Satrec objects built: {len(records)}")

    if len(records) < 2:
        print("[conjunction] Not enough valid records.")
        return pd.DataFrame()

    steps = int((scan_hours * 3600) / step_seconds)
    best  = {}

    for step_i in range(steps):
        t = start_time + timedelta(seconds=step_i * step_seconds)
        xyz, vel, valid_idx = _propagate_all(records, t)
        if xyz is None or len(xyz) < 2:
            continue

        tree = KDTree(xyz)
        pairs = tree.query_pairs(threshold_km)

        for (a, b) in pairs:
            rec_a = records[valid_idx[a]]
            rec_b = records[valid_idx[b]]

            # Ignore satellites belonging to the ISS
            if "ISS" in rec_a["name"] and "ISS" in rec_b["name"]:
                continue

            if "POISK" in rec_a["name"] and "ISS" in rec_b["name"]:
                continue

            if "POISK" in rec_b["name"] and "ISS" in rec_a["name"]:
                continue

            dist = float(np.linalg.norm(xyz[a] - xyz[b]))
            rv = float(np.linalg.norm(
                np.array(vel[a]) - np.array(vel[b])
            ))
            alt_km = float(
                (np.linalg.norm(xyz[a]) + np.linalg.norm(xyz[b])) / 2 - 6378
            )
            key = tuple(sorted([rec_a["norad_id"], rec_b["norad_id"]]))

            if key not in best or dist < best[key]["min_distance_km"]:
                best[key] = {
                    "norad_a":           rec_a["norad_id"],
                    "norad_b":           rec_b["norad_id"],
                    "sat_a":             rec_a["name"],
                    "sat_b":             rec_b["name"],
                    "min_distance_km":   round(dist, 4),
                    "relative_velocity": round(rv, 4),
                    "altitude_km":       round(alt_km, 2),
                    "time_of_closest_approach":
                        t.strftime("%Y-%m-%d %H:%M UTC"),
                }

        if (step_i + 1) % 50 == 0:
            print(f"[conjunction]   step {step_i+1}/{steps} | "
                  f"pairs so far: {len(best)}")

    if not best:
        print("[conjunction] No conjunction events found.")
        return pd.DataFrame()

    out = pd.DataFrame(list(best.values()))
    out["risk_level"] = out["min_distance_km"].apply(_risk_label)
    out = out.sort_values("min_distance_km").reset_index(drop=True)

    print(f"\n[conjunction] Done — {len(out)} conjunction events detected.")
    print(out["risk_level"].value_counts().to_string())
    return out


if __name__ == "__main__":
    import json
    from pathlib import Path

    data_file = Path("data/active_20260605.json")
    with open(data_file) as f:
        sat_df = pd.DataFrame(json.load(f))

    print(f"Loaded {len(sat_df)} satellites\n")

    results = find_conjunctions(
        sat_df,
        limit=3000,
        scan_hours=24,
        step_seconds=60,
        leo_only=True,
    )

    if not results.empty:
        out_path = Path("data/conjunctions.csv")
        results.to_csv(out_path, index=False)
        print(f"\nSaved → {out_path}")
        print("\nTop 10 closest approaches:")
        print(
            results[[
                "sat_a", "sat_b",
                "min_distance_km", "relative_velocity", "risk_level"
            ]].head(10).to_string(index=False)
        )