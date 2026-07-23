"""
propagator.py
SGP4 orbit propagation — converts orbital elements to ECI coordinates.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sgp4.api import Satrec


def get_position_from_omm(satellite_data, dt=None):
    """
    Get ECI position from orbital elements (OMM format).
    
    Uses simplified circular orbit approximation for ECI position calculation.
    This is sufficient for DBSCAN clustering which needs approximate positions.
    
    Parameters:
        satellite_data (dict): Satellite orbital elements from CelesTrak JSON
        dt (datetime): Time for propagation (default: current epoch)
    
    Returns:
        dict: x, y, z (ECI coordinates in km), altitude_km
    """
    # Extract orbital elements
    mean_motion = float(satellite_data.get("MEAN_MOTION", 15))
    eccentricity = float(satellite_data.get("ECCENTRICITY", 0))
    inclination = float(satellite_data.get("INCLINATION", 0)) * np.pi / 180
    raan = float(satellite_data.get("RA_OF_ASC_NODE", 0)) * np.pi / 180
    arg_perigee = float(satellite_data.get("ARG_OF_PERICENTER", 0)) * np.pi / 180
    mean_anomaly = float(satellite_data.get("MEAN_ANOMALY", 0)) * np.pi / 180
    
    # Calculate semi-major axis from mean motion
    MU = 398600.4418  # Earth's gravitational parameter (km^3/s^2)
    n_rad = mean_motion * (2 * np.pi) / 86400  # Convert rev/day to rad/s
    a = (MU / (n_rad ** 2)) ** (1 / 3)  # Semi-major axis in km
    altitude_km = a - 6378.0  # Altitude above Earth's surface
    
    # Simplified circular orbit approximation for position
    # For DBSCAN clustering, we need approximate 3D positions
    # This is much faster than full SGP4 propagation and sufficient for clustering
    
    # Calculate true anomaly (approximate as mean anomaly for low eccentricity)
    true_anomaly = mean_anomaly
    
    # Calculate position in orbital plane
    r = a * (1 - eccentricity * np.cos(true_anomaly))  # Distance from Earth center
    x_orbital = r * np.cos(true_anomaly)
    y_orbital = r * np.sin(true_anomaly)
    
    # Rotate to ECI coordinates using orbital elements
    # 1. Rotate by argument of perigee around z-axis
    x1 = x_orbital * np.cos(arg_perigee) - y_orbital * np.sin(arg_perigee)
    y1 = x_orbital * np.sin(arg_perigee) + y_orbital * np.cos(arg_perigee)
    z1 = 0
    
    # 2. Rotate by inclination around x-axis
    x2 = x1
    y2 = y1 * np.cos(inclination) - z1 * np.sin(inclination)
    z2 = y1 * np.sin(inclination) + z1 * np.cos(inclination)
    
    # 3. Rotate by RAAN around z-axis
    x_eci = x2 * np.cos(raan) - y2 * np.sin(raan)
    y_eci = x2 * np.sin(raan) + y2 * np.cos(raan)
    z_eci = z2
    
    return {
        "x": x_eci,
        "y": y_eci,
        "z": z_eci,
        "altitude_km": altitude_km
    }


def get_all_positions(satellites_df, dt=None, max_sats=None):
    """
    Get ECI positions for multiple satellites.
    
    Parameters:
        satellites_df (pd.DataFrame): DataFrame with orbital elements
        dt (datetime): Time for propagation (default: current epoch)
        max_sats (int): Maximum number of satellites to process (for performance)
    
    Returns:
        pd.DataFrame: DataFrame with NORAD_CAT_ID, OBJECT_NAME, x, y, z, altitude_km
    """
    results = []
    
    satellites_to_process = satellites_df.head(max_sats) if max_sats else satellites_df
    
    for idx, sat in satellites_to_process.iterrows():
        pos = get_position_from_omm(sat.to_dict(), dt)
        if pos is not None:
            results.append({
                "NORAD_CAT_ID": sat.get("NORAD_CAT_ID", idx),
                "OBJECT_NAME": sat.get("OBJECT_NAME", f"SAT_{idx}"),
                "x": pos["x"],
                "y": pos["y"],
                "z": pos["z"],
                "altitude_km": pos["altitude_km"]
            })
    
    return pd.DataFrame(results)
