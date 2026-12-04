"""Geospatial distance and travel-time helper functions."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088
WALKING_SPEED_KMH = 4.8


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute great-circle distance in kilometers between coordinates."""
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return EARTH_RADIUS_KM * c


def estimate_walk_minutes(distance_km: float | np.ndarray) -> float | np.ndarray:
    """Estimate walking duration in minutes using standard urban walking speed."""
    return (distance_km / WALKING_SPEED_KMH) * 60.0
