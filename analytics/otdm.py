import pandas as pd
import numpy as np

def run_otdm_analysis(df):
    """
    Orbital Traffic Density Metric (OTDM)

    Calculates:
    - Approximate orbital altitude from mean motion
    - 50 km altitude shells
    - Satellite density by altitude shell and inclination band

    Returns:
    {
        "pivot": Heatmap dataframe,
        "top_cell": Most congested orbital cell
    }
    """

    working_df = df.copy()

    # ==================================================
    # Constants
    # ==================================================

    MU = 398600.4418      # km³/s²
    EARTH_RADIUS = 6378   # km

    # ==================================================
    # Convert Mean Motion to Numeric
    # ==================================================

    working_df["MEAN_MOTION"] = pd.to_numeric(
        working_df["MEAN_MOTION"],
        errors="coerce"
    )

    working_df = working_df.dropna(
        subset=["MEAN_MOTION"]
    )

    # ==================================================
    # Mean Motion → Altitude
    # ==================================================

    n = working_df["MEAN_MOTION"]

    # rev/day → rad/sec
    n_rad = n * (2 * np.pi) / 86400

    # Semi-major axis
    a = (MU / (n_rad ** 2)) ** (1 / 3)

    # Altitude above Earth
    working_df["ALTITUDE"] = a - EARTH_RADIUS

    # ==================================================
    # Remove Invalid Altitudes
    # ==================================================

    working_df = working_df[
        working_df["ALTITUDE"] > 0
    ]

    # ==================================================
    # Create 50 km Altitude Shells
    # ==================================================

    working_df["ALTITUDE_SHELL"] = (
        np.floor(
            working_df["ALTITUDE"] / 50
        ) * 50
    ).astype(int)

    # ==================================================
    # Group by Altitude Shell + Inclination Band
    # ==================================================

    grouped = (
        working_df
        .groupby(
            ["ALTITUDE_SHELL", "INC_BAND"],
            observed=True
        )
        .size()
        .reset_index(name="count")
    )

    grouped = grouped[
        grouped["count"] > 0
    ]

    # ==================================================
    # OTDM %
    # ==================================================

    total_satellites = len(working_df)

    grouped["otdm_pct"] = (
        grouped["count"]
        / total_satellites
    ) * 100

    # ==================================================
    # Heatmap Pivot Table
    # ==================================================

    pivot = grouped.pivot(
        index="ALTITUDE_SHELL",
        columns="INC_BAND",
        values="otdm_pct"
    ).fillna(0)

    # ==================================================
    # Most Congested Cell
    # ==================================================

    if len(grouped) > 0:

        top_row = grouped.loc[
            grouped["count"].idxmax()
        ]

        top_cell = {
            "altitude_shell": int(
                top_row["ALTITUDE_SHELL"]
            ),
            "inclination_band": str(
                top_row["INC_BAND"]
            ),
            "count": int(
                top_row["count"]
            ),
            "otdm_pct": round(
                float(top_row["otdm_pct"]),
                2
            )
        }

    else:

        top_cell = None

    return {
        "pivot": pivot,
        "top_cell": top_cell
    }
