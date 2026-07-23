"""Regression tests for the orbital traffic intelligence pipeline."""

import pandas as pd

from ml.train_model import build_feature_frame_from_satellite_pair, get_feature_columns


def test_build_feature_frame_from_satellite_pair_returns_expected_columns():
    """A satellite pair should be converted into a feature row that matches the trained schema."""
    satellite_a = {
        "OBJECT_NAME": "STARLINK-1000",
        "NORAD_CAT_ID": 1000,
        "MEAN_MOTION": 15.2,
        "ECCENTRICITY": 0.0012,
        "INCLINATION": 53.0,
    }
    satellite_b = {
        "OBJECT_NAME": "STARLINK-1001",
        "NORAD_CAT_ID": 1001,
        "MEAN_MOTION": 15.7,
        "ECCENTRICITY": 0.0015,
        "INCLINATION": 54.0,
    }

    feature_frame = build_feature_frame_from_satellite_pair(satellite_a, satellite_b)

    assert isinstance(feature_frame, pd.DataFrame)
    assert not feature_frame.empty
    assert set(get_feature_columns()) <= set(feature_frame.columns)
    assert feature_frame.loc[0, "inclination_a"] == 53.0
    assert feature_frame.loc[0, "inclination_b"] == 54.0
