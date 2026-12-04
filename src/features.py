"""Feature engineering and scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.geo_utils import estimate_walk_minutes

RAW_INPUT_COLUMNS = [
    "mode",
    "weather",
    "direct_distance_km",
    "route_distance_km",
    "walk_to_station_km",
    "walk_from_station_km",
    "base_headway_min",
    "station_reliability",
    "num_transfers",
    "num_stops",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "traffic_congestion_idx",
    "crowding_level",
    "has_incident",
    "scheduled_duration_min",
]

CATEGORICAL_FEATURES = ["mode", "weather"]

NUMERIC_FEATURES = [
    "direct_distance_km",
    "route_distance_km",
    "walk_to_station_km",
    "walk_from_station_km",
    "total_walk_km",
    "estimated_walk_min",
    "base_headway_min",
    "station_reliability",
    "num_transfers",
    "num_stops",
    "detour_ratio",
    "stops_per_km",
    "is_weekend",
    "is_rush_hour",
    "traffic_congestion_idx",
    "crowding_level",
    "has_incident",
    "scheduled_duration_min",
    "congestion_x_distance",
    "crowding_x_headway",
    "transfer_x_congestion",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


class TransitFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature transformer for multi-modal urban transit trips."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        df["total_walk_km"] = df["walk_to_station_km"] + df["walk_from_station_km"]
        df["estimated_walk_min"] = estimate_walk_minutes(df["total_walk_km"])
        df["detour_ratio"] = df["route_distance_km"] / np.maximum(0.1, df["direct_distance_km"])
        df["stops_per_km"] = df["num_stops"] / np.maximum(0.2, df["route_distance_km"])

        # Interaction terms capturing non-linear traffic & crowding physics
        df["congestion_x_distance"] = df["traffic_congestion_idx"] * df["route_distance_km"]
        df["crowding_x_headway"] = df["crowding_level"] * df["base_headway_min"]
        df["transfer_x_congestion"] = df["num_transfers"] * df["traffic_congestion_idx"]

        # Cyclical temporal encoding
        hour_angle = 2.0 * np.pi * df["hour_of_day"] / 24.0
        dow_angle = 2.0 * np.pi * df["day_of_week"] / 7.0
        df["hour_sin"] = np.sin(hour_angle)
        df["hour_cos"] = np.cos(hour_angle)
        df["dow_sin"] = np.sin(dow_angle)
        df["dow_cos"] = np.cos(dow_angle)

        return df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def build_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """Create preprocessing pipeline combining feature engineering and encoding."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("engineer", TransitFeatureEngineer()),
            ("preprocess", col_transformer),
        ]
    )
