import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import OTDM helper from existing analytics package for consistency.
from analytics.otdm import run_otdm_analysis

# Define the known inclination bands for this project.
INCLINATION_BINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 180]
INCLINATION_LABELS = [
    "0-10°", "10-20°", "20-30°", "30-40°",
    "40-50°", "50-60°", "60-70°", "70-80°",
    "80-90°", "90-100°", "100-110°",
    "110-120°", "120-180°"
]
ORB_REGIMES = ["LEO", "MEO", "GEO"]
RISK_LABELS = ["Low", "Medium", "High"]


def load_data():
    """Load conjunction results and the active orbital catalog."""
    data_dir = ROOT / "data"
    conjunction_path = data_dir / "conjunctions.csv"
    active_path = data_dir / "active_20260605.json"

    conjunction_df = pd.read_csv(conjunction_path)
    with open(active_path, "r", encoding="utf-8") as handle:
        active_records = pd.read_json(handle)

    active_df = pd.DataFrame(active_records)

    return conjunction_df, active_df


def attach_orbital_metrics(active_df: pd.DataFrame) -> pd.DataFrame:
    """Attach derived orbital metrics to the active catalog."""
    result = active_df.copy()

    result["MEAN_MOTION"] = pd.to_numeric(result["MEAN_MOTION"], errors="coerce")
    result["INCLINATION"] = pd.to_numeric(result["INCLINATION"], errors="coerce")
    result["ECCENTRICITY"] = pd.to_numeric(result["ECCENTRICITY"], errors="coerce")

    # Reproduce the orbital altitude calculation from the analytics OTDM module.
    MU = 398600.4418
    EARTH_RADIUS = 6378
    n_rad = result["MEAN_MOTION"] * (2 * np.pi) / 86400
    result["ALTITUDE"] = (MU / (n_rad ** 2)) ** (1 / 3) - EARTH_RADIUS

    result["ALTITUDE_SHELL"] = (
        np.floor(result["ALTITUDE"] / 50) * 50
    ).astype("Int64")

    result["INC_BAND"] = pd.cut(
        result["INCLINATION"],
        bins=INCLINATION_BINS,
        labels=INCLINATION_LABELS,
        include_lowest=True,
    )

    # Compute OTDM for the full orbital catalog and merge per object.
    otdm_result = run_otdm_analysis(result)
    pivot = otdm_result["pivot"]

    result["otdm_pct"] = result.apply(
        lambda row: pivot.loc[row["ALTITUDE_SHELL"], str(row["INC_BAND"])]
        if pd.notna(row["ALTITUDE_SHELL"]) and str(row["INC_BAND"]) in pivot.columns
        else 0.0,
        axis=1,
    )

    # Count of objects in the same shell/band cell.
    congestion = (
        result.groupby(["ALTITUDE_SHELL", "INC_BAND"], observed=True)
        .size()
        .reset_index(name="cell_count")
    )
    result = result.merge(congestion, on=["ALTITUDE_SHELL", "INC_BAND"], how="left")

    return result


def orbital_regime_from_altitude(altitude_km: float) -> str:
    """Convert altitude into a standard orbital regime label."""
    if pd.isna(altitude_km):
        return "Unknown"
    if altitude_km < 2000:
        return "LEO"
    if altitude_km < 35786:
        return "MEO"
    return "GEO"


def create_features(conjunction_df: pd.DataFrame, active_df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features for each conjunction event."""
    catalog = attach_orbital_metrics(active_df)

    left = catalog.rename(columns={
        "NORAD_CAT_ID": "norad_a",
        "INCLINATION": "inclination_a",
        "ECCENTRICITY": "eccentricity_a",
        "MEAN_MOTION": "mean_motion_a",
        "ALTITUDE": "altitude_a",
        "ALTITUDE_SHELL": "altitude_shell_a",
        "INC_BAND": "inclination_band_a",
        "otdm_pct": "otdm_pct_a",
        "cell_count": "cell_count_a",
    })[
        [
            "norad_a",
            "inclination_a",
            "eccentricity_a",
            "mean_motion_a",
            "altitude_a",
            "altitude_shell_a",
            "inclination_band_a",
            "otdm_pct_a",
            "cell_count_a",
        ]
    ]

    right = catalog.rename(columns={
        "NORAD_CAT_ID": "norad_b",
        "INCLINATION": "inclination_b",
        "ECCENTRICITY": "eccentricity_b",
        "MEAN_MOTION": "mean_motion_b",
        "ALTITUDE": "altitude_b",
        "ALTITUDE_SHELL": "altitude_shell_b",
        "INC_BAND": "inclination_band_b",
        "otdm_pct": "otdm_pct_b",
        "cell_count": "cell_count_b",
    })[
        [
            "norad_b",
            "inclination_b",
            "eccentricity_b",
            "mean_motion_b",
            "altitude_b",
            "altitude_shell_b",
            "inclination_band_b",
            "otdm_pct_b",
            "cell_count_b",
        ]
    ]

    dataset = conjunction_df.copy()
    dataset = dataset.merge(left, on="norad_a", how="left")
    dataset = dataset.merge(right, on="norad_b", how="left")

    dataset["altitude_shell"] = (
        np.floor(dataset["altitude_km"] / 50) * 50
    ).astype("Int64")

    dataset["mean_inclination"] = dataset[["inclination_a", "inclination_b"]].mean(axis=1)
    dataset["inclination_band"] = pd.cut(
        dataset["mean_inclination"],
        bins=INCLINATION_BINS,
        labels=INCLINATION_LABELS,
        include_lowest=True,
    )

    dataset["orbital_regime"] = dataset["altitude_km"].apply(orbital_regime_from_altitude)

    # Map event-level OTDM and congestion from the same cell definition.
    orbital_cells = (
        catalog.groupby(["ALTITUDE_SHELL", "INC_BAND"], observed=True)
        .agg(cell_count=("NORAD_CAT_ID", "size"), otdm_pct=("otdm_pct", "mean"))
        .reset_index()
    )
    orbital_cells["ALTITUDE_SHELL"] = orbital_cells["ALTITUDE_SHELL"].astype("Int64")
    orbital_cells["INC_BAND"] = orbital_cells["INC_BAND"].astype(str)

    dataset = dataset.merge(
        orbital_cells,
        left_on=["altitude_shell", "inclination_band"],
        right_on=["ALTITUDE_SHELL", "INC_BAND"],
        how="left",
    )

    dataset["congestion_score"] = (
        dataset["otdm_pct"].fillna(0) * (1 + np.log1p(dataset["cell_count"].fillna(0)))
    )

    # Create pair-level aggregate features for ML.
    dataset["inclination_diff"] = (
        dataset["inclination_a"] - dataset["inclination_b"]
    ).abs()
    dataset["eccentricity_diff"] = (
        dataset["eccentricity_a"] - dataset["eccentricity_b"]
    ).abs()
    dataset["mean_motion_diff"] = (
        dataset["mean_motion_a"] - dataset["mean_motion_b"]
    ).abs()

    # Keep only the engineered columns and target.
    feature_columns = [
        "altitude_km",
        "relative_velocity",
        "min_distance_km",
        "altitude_shell",
        "inclination_band",
        "orbital_regime",
        "otdm_pct",
        "congestion_score",
        "inclination_a",
        "inclination_b",
        "eccentricity_a",
        "eccentricity_b",
        "mean_motion_a",
        "mean_motion_b",
        "altitude_a",
        "altitude_b",
        "cell_count_a",
        "cell_count_b",
        "inclination_diff",
        "eccentricity_diff",
        "mean_motion_diff",
        "risk_level",
    ]
    dataset = dataset[feature_columns].copy()

    return dataset


def encode_target(dataset: pd.DataFrame) -> pd.DataFrame:
    """Encode the risk label into a numeric target."""
    dataset = dataset.copy()
    dataset["risk_level"] = dataset["risk_level"].astype(str).str.title()
    dataset["target"] = dataset["risk_level"].map({"Low": 0, "Medium": 1, "High": 2})
    dataset["target"] = dataset["target"].fillna(-1).astype(int)
    return dataset


def preprocess_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables, normalize numerical features, and handle missing values."""
    dataset = dataset.copy()

    # Fill missing numerical values with medians and categorical with unknown.
    numeric_cols = [
        "altitude_km",
        "relative_velocity",
        "min_distance_km",
        "otdm_pct",
        "congestion_score",
        "inclination_a",
        "inclination_b",
        "eccentricity_a",
        "eccentricity_b",
        "mean_motion_a",
        "mean_motion_b",
        "altitude_a",
        "altitude_b",
        "cell_count_a",
        "cell_count_b",
        "inclination_diff",
        "eccentricity_diff",
        "mean_motion_diff",
    ]

    for column in numeric_cols:
        if column in dataset.columns:
            median_value = dataset[column].median(skipna=True)
            dataset[column] = dataset[column].fillna(median_value)

    for categorical_col in ["inclination_band", "orbital_regime"]:
        if categorical_col in dataset.columns:
            dataset[categorical_col] = dataset[categorical_col].astype(str).fillna("Unknown")

    encoder = OrdinalEncoder(categories=[INCLINATION_LABELS, ORB_REGIMES], dtype=int)
    dataset[["inclination_band_encoded", "orbital_regime_encoded"]] = encoder.fit_transform(
        dataset[["inclination_band", "orbital_regime"]]
    )

    scaler = StandardScaler()
    dataset[[
        "altitude_km",
        "relative_velocity",
        "min_distance_km",
        "otdm_pct",
        "congestion_score",
        "inclination_a",
        "inclination_b",
        "eccentricity_a",
        "eccentricity_b",
        "mean_motion_a",
        "mean_motion_b",
        "altitude_a",
        "altitude_b",
        "cell_count_a",
        "cell_count_b",
        "inclination_diff",
        "eccentricity_diff",
        "mean_motion_diff",
    ]] = scaler.fit_transform(dataset[numeric_cols])

    # Drop text columns no longer needed for modeling.
    dataset = dataset.drop(columns=["inclination_band", "orbital_regime", "risk_level"], errors="ignore")

    return dataset


def save_dataset(dataset: pd.DataFrame) -> None:
    """Save the processed ML dataset to disk."""
    output_path = ROOT / "data" / "ml_dataset.csv"
    dataset.to_csv(output_path, index=False)


def main():
    conjunction_df, active_df = load_data()
    dataset = create_features(conjunction_df, active_df)
    dataset = encode_target(dataset)
    dataset = preprocess_dataset(dataset)
    save_dataset(dataset)

    print("Feature engineering complete.")
    print(f"Number of samples: {len(dataset)}")
    print(f"Feature names: {list(dataset.columns)}")
    print(f"Target distribution:\n{dataset['target'].value_counts().sort_index().to_dict()}")
    print(f"Dataset shape: {dataset.shape}")
    print(f"Missing values after preprocessing:\n{dataset.isna().sum().to_dict()}")


if __name__ == "__main__":
    main()
