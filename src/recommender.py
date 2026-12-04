"""Multi-modal nearest-transport & fastest-route ML recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DELAY_MODEL_FILE,
    ETA_MODEL_FILE,
    STATIONS_FILE,
    TRANSPORT_MODES,
)
from src.features import RAW_INPUT_COLUMNS
from src.geo_utils import estimate_walk_minutes, haversine_km

StrategyType = Literal["balanced", "fastest", "most_reliable", "nearest_stop"]

MODE_LABELS = {
    "metro": "Metro (Subway)",
    "brt": "BRT (Dedicated Corridor)",
    "bus": "Public Bus",
    "microbus": "Microbus",
    "taxi": "Taxi / Ride-Hailing",
    "walk": "Walking Only",
}

MODE_DETOUR_FACTOR = {
    "metro": 1.22,
    "brt": 1.26,
    "bus": 1.35,
    "microbus": 1.30,
    "taxi": 1.18,
}

MODE_NOMINAL_SPEED_KMH = {
    "metro": 40.0,
    "brt": 32.0,
    "taxi": 29.0,
    "microbus": 24.0,
    "bus": 20.0,
}

MODE_STOPS_PER_KM = {
    "metro": 0.9,
    "brt": 0.7,
    "bus": 1.6,
    "microbus": 1.4,
    "taxi": 0.2,
}


@dataclass
class RouteRecommendation:
    rank: int
    mode: str
    mode_label: str
    origin_station: str
    dest_station: str
    line_name: str
    origin_station_lat: float
    origin_station_lon: float
    dest_station_lat: float
    dest_station_lon: float
    walk_to_station_km: float
    walk_from_station_km: float
    total_walk_min: float
    route_distance_km: float
    num_transfers: int
    scheduled_duration_min: float
    predicted_duration_min: float
    predicted_delay_min: float
    delay_probability: float
    on_time_probability: float
    score: float
    is_recommended: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class TransitRecommender:
    """Recommends the fastest and most reliable transport mode and nearest stops."""

    def __init__(
        self,
        stations_path=STATIONS_FILE,
        eta_model_path=ETA_MODEL_FILE,
        delay_model_path=DELAY_MODEL_FILE,
    ) -> None:
        self.stations_df = pd.read_csv(stations_path)
        self.eta_model = joblib.load(eta_model_path)
        self.delay_model = joblib.load(delay_model_path)

    def find_nearest_stations(
        self, lat: float, lon: float, top_k: int = 5
    ) -> pd.DataFrame:
        """Return the closest stations across all modes to the given coordinates."""
        df = self.stations_df.copy()
        df["distance_km"] = np.round(
            haversine_km(lat, lon, df["lat"].to_numpy(), df["lon"].to_numpy()), 3
        )
        df["walk_min"] = np.round(estimate_walk_minutes(df["distance_km"]), 1)
        return df.sort_values("distance_km").head(top_k).reset_index(drop=True)

    def _build_candidate_features(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        hour_of_day: int,
        day_of_week: int,
        weather: str,
        traffic_congestion_idx: float,
        crowding_level: float,
        has_incident: int,
    ) -> tuple[pd.DataFrame, list[dict]]:
        direct_dist = max(0.3, float(haversine_km(origin_lat, origin_lon, dest_lat, dest_lon)))
        is_weekend = int(day_of_week in (4, 5))
        is_rush_hour = int(
            (is_weekend == 0) and ((7 <= hour_of_day <= 10) or (14 <= hour_of_day <= 18))
        )

        feature_rows = []
        meta_rows = []

        for mode in TRANSPORT_MODES:
            sub = self.stations_df[self.stations_df["mode"] == mode].reset_index(drop=True)
            d_orig = haversine_km(origin_lat, origin_lon, sub["lat"].to_numpy(), sub["lon"].to_numpy())
            d_dest = haversine_km(dest_lat, dest_lon, sub["lat"].to_numpy(), sub["lon"].to_numpy())

            orig_idx = int(np.argmin(d_orig))
            dest_idx = int(np.argmin(d_dest))

            # If nearest boarding and exit station are identical on a non-taxi mode, pick 2nd closest exit
            if mode != "taxi" and orig_idx == dest_idx and len(sub) > 1 and direct_dist > 1.5:
                sorted_dest = np.argsort(d_dest)
                dest_idx = int(sorted_dest[1])

            orig_station = sub.iloc[orig_idx]
            dest_station = sub.iloc[dest_idx]

            if mode == "taxi":
                walk_to_km = 0.08
                walk_from_km = 0.08
                orig_station_name = "Doorstep Pickup"
                dest_station_name = "Direct Drop-off"
                o_lat, o_lon = origin_lat, origin_lon
                d_lat, d_lon = dest_lat, dest_lon
            else:
                walk_to_km = float(d_orig[orig_idx])
                walk_from_km = float(d_dest[dest_idx])
                orig_station_name = str(orig_station["station_name"])
                dest_station_name = str(dest_station["station_name"])
                o_lat, o_lon = float(orig_station["lat"]), float(orig_station["lon"])
                d_lat, d_lon = float(dest_station["lat"]), float(dest_station["lon"])

            route_dist_km = max(0.5, direct_dist * MODE_DETOUR_FACTOR[mode])
            num_stops = max(1, int(round(route_dist_km * MODE_STOPS_PER_KM[mode])))

            if mode == "taxi":
                num_transfers = 0
            elif orig_station["line_name"] != dest_station["line_name"]:
                num_transfers = 1
            elif mode == "metro" and direct_dist > 16:
                num_transfers = 1
            elif mode in ("bus", "microbus") and direct_dist > 14:
                num_transfers = 1
            else:
                num_transfers = 0

            base_headway = float(orig_station["avg_headway_min"])
            station_rel = float(orig_station["reliability_score"])

            walk_time_min = float(estimate_walk_minutes(walk_to_km + walk_from_km))
            sched_wait_min = 0.5 * base_headway + num_transfers * 3.0
            sched_ride_min = (route_dist_km / MODE_NOMINAL_SPEED_KMH[mode]) * 60.0 + num_stops * 0.25
            scheduled_duration_min = walk_time_min + sched_wait_min + sched_ride_min

            feature_rows.append(
                {
                    "mode": mode,
                    "weather": weather,
                    "direct_distance_km": round(direct_dist, 3),
                    "route_distance_km": round(route_dist_km, 3),
                    "walk_to_station_km": round(walk_to_km, 3),
                    "walk_from_station_km": round(walk_from_km, 3),
                    "base_headway_min": round(base_headway, 2),
                    "station_reliability": round(station_rel, 3),
                    "num_transfers": num_transfers,
                    "num_stops": num_stops,
                    "hour_of_day": int(hour_of_day),
                    "day_of_week": int(day_of_week),
                    "is_weekend": is_weekend,
                    "is_rush_hour": is_rush_hour,
                    "traffic_congestion_idx": float(traffic_congestion_idx),
                    "crowding_level": float(crowding_level),
                    "has_incident": int(has_incident),
                    "scheduled_duration_min": round(scheduled_duration_min, 2),
                }
            )

            meta_rows.append(
                {
                    "mode": mode,
                    "origin_station": orig_station_name,
                    "dest_station": dest_station_name,
                    "line_name": str(orig_station["line_name"]),
                    "origin_station_lat": o_lat,
                    "origin_station_lon": o_lon,
                    "dest_station_lat": d_lat,
                    "dest_station_lon": d_lon,
                    "total_walk_min": round(walk_time_min, 1),
                }
            )

        return pd.DataFrame(feature_rows, columns=RAW_INPUT_COLUMNS), meta_rows

    def recommend(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        hour_of_day: int = 8,
        day_of_week: int = 1,
        weather: str = "clear",
        traffic_congestion_idx: float = 0.65,
        crowding_level: float = 0.60,
        has_incident: int = 0,
        strategy: StrategyType = "balanced",
        include_taxi: bool = True,
    ) -> list[RouteRecommendation]:
        """Rank all candidate transport options using trained ETA and delay-risk models."""
        X_cand, meta_rows = self._build_candidate_features(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            weather=weather,
            traffic_congestion_idx=traffic_congestion_idx,
            crowding_level=crowding_level,
            has_incident=has_incident,
        )

        eta_preds = self.eta_model.predict(X_cand)
        delay_probs = self.delay_model.predict_proba(X_cand)[:, 1]

        candidates: list[RouteRecommendation] = []
        for idx, meta in enumerate(meta_rows):
            mode = meta["mode"]
            if mode == "taxi" and not include_taxi:
                continue

            row = X_cand.iloc[idx]
            pred_dur = max(float(meta["total_walk_min"]) + 2.0, float(eta_preds[idx]))
            sched_dur = float(row["scheduled_duration_min"])
            pred_delay = max(0.0, pred_dur - sched_dur)
            d_prob = float(np.clip(delay_probs[idx], 0.0, 1.0))

            if strategy == "fastest":
                score = pred_dur
            elif strategy == "most_reliable":
                score = d_prob * 100.0 + pred_dur * 0.25
            elif strategy == "nearest_stop":
                score = float(meta["total_walk_min"]) * 2.0 + pred_dur * 0.5 + d_prob * 6.0
            else:  # balanced
                score = pred_dur + 12.0 * d_prob

            candidates.append(
                RouteRecommendation(
                    rank=0,
                    mode=mode,
                    mode_label=MODE_LABELS[mode],
                    origin_station=meta["origin_station"],
                    dest_station=meta["dest_station"],
                    line_name=meta["line_name"],
                    origin_station_lat=meta["origin_station_lat"],
                    origin_station_lon=meta["origin_station_lon"],
                    dest_station_lat=meta["dest_station_lat"],
                    dest_station_lon=meta["dest_station_lon"],
                    walk_to_station_km=float(row["walk_to_station_km"]),
                    walk_from_station_km=float(row["walk_from_station_km"]),
                    total_walk_min=float(meta["total_walk_min"]),
                    route_distance_km=float(row["route_distance_km"]),
                    num_transfers=int(row["num_transfers"]),
                    scheduled_duration_min=round(sched_dur, 1),
                    predicted_duration_min=round(pred_dur, 1),
                    predicted_delay_min=round(pred_delay, 1),
                    delay_probability=round(d_prob, 3),
                    on_time_probability=round(1.0 - d_prob, 3),
                    score=round(score, 2),
                    is_recommended=False,
                    reason="",
                )
            )

        # Add direct walking option for short distances (<= 3.5 km)
        direct_km = float(haversine_km(origin_lat, origin_lon, dest_lat, dest_lon))
        if direct_km <= 3.5:
            walk_route_km = direct_km * 1.15
            walk_dur = float(estimate_walk_minutes(walk_route_km))
            if strategy == "fastest":
                w_score = walk_dur
            elif strategy == "most_reliable":
                w_score = walk_dur * 0.25
            elif strategy == "nearest_stop":
                w_score = walk_dur * 0.5
            else:
                w_score = walk_dur

            candidates.append(
                RouteRecommendation(
                    rank=0,
                    mode="walk",
                    mode_label=MODE_LABELS["walk"],
                    origin_station="Current Location",
                    dest_station="Destination",
                    line_name="Direct Footpath",
                    origin_station_lat=origin_lat,
                    origin_station_lon=origin_lon,
                    dest_station_lat=dest_lat,
                    dest_station_lon=dest_lon,
                    walk_to_station_km=round(walk_route_km, 3),
                    walk_from_station_km=0.0,
                    total_walk_min=round(walk_dur, 1),
                    route_distance_km=round(walk_route_km, 3),
                    num_transfers=0,
                    scheduled_duration_min=round(walk_dur, 1),
                    predicted_duration_min=round(walk_dur, 1),
                    predicted_delay_min=0.0,
                    delay_probability=0.0,
                    on_time_probability=1.0,
                    score=round(w_score, 2),
                    is_recommended=False,
                    reason="Short distance with zero waiting and zero traffic delay.",
                )
            )

        candidates.sort(key=lambda c: c.score)
        for i, cand in enumerate(candidates, start=1):
            cand.rank = i
            cand.is_recommended = i == 1

        if len(candidates) >= 2:
            best = candidates[0]
            second = candidates[1]
            time_diff = round(second.predicted_duration_min - best.predicted_duration_min, 1)
            risk_diff = round((second.delay_probability - best.delay_probability) * 100.0, 1)
            if not best.reason:
                parts = []
                if time_diff > 0:
                    parts.append(f"{time_diff} min faster than {second.mode_label}")
                if risk_diff > 0:
                    parts.append(f"{risk_diff}% lower delay risk")
                if not parts:
                    parts.append(f"Best overall trade-off under {strategy} routing")
                best.reason = "Optimal choice: " + ", ".join(parts) + "."
            for cand in candidates[1:]:
                if not cand.reason:
                    extra_min = round(cand.predicted_duration_min - best.predicted_duration_min, 1)
                    cand.reason = (
                        f"+{extra_min} min vs best"
                        if extra_min >= 0
                        else f"{abs(extra_min)} min faster, but higher delay risk ({round(cand.delay_probability * 100)}%)"
                    )

        return candidates
