from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = ROOT / "data" / "conjunctions.csv"
EXPECTED_COLUMNS = [
    "sat_a",
    "sat_b",
    "min_distance_km",
    "relative_velocity",
    "altitude_km",
    "risk_level",
]


@st.cache_data(show_spinner=False)
def load_conjunction_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Load conjunction results safely and normalize the schema."""
    path = Path(csv_path) if csv_path else DEFAULT_CSV_PATH

    if not path.exists():
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    try:
        raw_df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    if raw_df.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    normalized = raw_df.copy()

    rename_map = {
        "Satellite A": "sat_a",
        "Satellite B": "sat_b",
        "satellite_a": "sat_a",
        "satellite_b": "sat_b",
        "Minimum Distance (km)": "min_distance_km",
        "Relative Velocity (km/s)": "relative_velocity",
        "Relative Velocity": "relative_velocity",
        "Altitude (km)": "altitude_km",
        "Risk Level": "risk_level",
    }
    normalized = normalized.rename(columns=rename_map)

    for column in EXPECTED_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = np.nan

    normalized["sat_a"] = normalized["sat_a"].fillna("Unknown").astype(str).str.strip()
    normalized["sat_b"] = normalized["sat_b"].fillna("Unknown").astype(str).str.strip()
    normalized["min_distance_km"] = pd.to_numeric(
        normalized["min_distance_km"], errors="coerce"
    )
    normalized["relative_velocity"] = pd.to_numeric(
        normalized["relative_velocity"], errors="coerce"
    )
    normalized["altitude_km"] = pd.to_numeric(
        normalized["altitude_km"], errors="coerce"
    )

    normalized["risk_level"] = normalized["risk_level"].fillna("").astype(str)
    normalized["risk_level"] = normalized["risk_level"].apply(_normalize_risk_level)

    return (
        normalized[EXPECTED_COLUMNS]
        .sort_values("min_distance_km", ascending=True, na_position="last")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def summarize_conjunctions(df: pd.DataFrame) -> Dict[str, int]:
    """Create counts for the main conjunction KPI cards."""
    if df.empty:
        return {"total": 0, "high": 0, "medium": 0, "low": 0}

    counts = df["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    return {
        "total": int(len(df)),
        "high": int(counts.get("High", 0)),
        "medium": int(counts.get("Medium", 0)),
        "low": int(counts.get("Low", 0)),
    }


def _normalize_risk_level(value: object) -> str:
    if value is None:
        return "Low"

    text = str(value).strip().lower()
    if text in {"high", "h"}:
        return "High"
    if text in {"medium", "med", "m"}:
        return "Medium"
    if text in {"low", "l"}:
        return "Low"

    if pd.isna(value):
        return "Low"

    if isinstance(value, (int, float)) and np.isfinite(value):
        if value < 1:
            return "High"
        if value < 5:
            return "Medium"
    return "Low"


def get_risk_color(risk_level: str) -> str:
    colors = {"High": "#F87171", "Medium": "#FBBF24", "Low": "#34D399"}
    return colors.get(str(risk_level).strip().title(), "#8B949E")
