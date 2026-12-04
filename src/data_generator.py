"""Synthetic multi-modal urban transit dataset generator.

Creates:
1. `stations.csv`: Multi-modal stations/stops (Metro, BRT, Bus, Microbus, Taxi hubs).
2. `transit_trips.csv`: Historical trip observations with realistic traffic, weather,
   headway, transfer, incident, and delay dynamics suitable for ML training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DELAY_THRESHOLD_MIN,
    RANDOM_STATE,
    STATIONS_FILE,
    TRIPS_FILE,
    WEATHER_CONDITIONS,
    ensure_directories,
)
from src.geo_utils import estimate_walk_minutes, haversine_km


def build_station_catalog() -> pd.DataFrame:
    """Build a realistic multi-modal transit station & stop catalog."""
    raw_stations = [
        # Metro Line 1 / 2 / 3 hubs
        ("ST_M01", "Ramses (Al-Shohadaa)", "metro", "Metro L1/L2", 30.0619, 31.2461, 4.0, 0.94, 1),
        ("ST_M02", "Sadat (Tahrir)", "metro", "Metro L1/L2", 30.0444, 31.2357, 4.0, 0.95, 1),
        ("ST_M03", "Attaba", "metro", "Metro L2/L3", 30.0524, 31.2468, 4.5, 0.93, 1),
        ("ST_M04", "Nasser", "metro", "Metro L1/L3", 30.0536, 31.2389, 4.5, 0.94, 1),
        ("ST_M05", "Dokki", "metro", "Metro L2", 30.0385, 31.2121, 5.0, 0.93, 2),
        ("ST_M06", "Cairo University", "metro", "Metro L2/L3", 30.0261, 31.2012, 4.5, 0.92, 1),
        ("ST_M07", "Giza", "metro", "Metro L2", 30.0106, 31.2068, 5.0, 0.91, 1),
        ("ST_M08", "Maadi", "metro", "Metro L1", 29.9602, 31.2577, 5.5, 0.93, 2),
        ("ST_M09", "Helwan", "metro", "Metro L1", 29.8490, 31.3342, 6.5, 0.90, 2),
        ("ST_M10", "Abbasia", "metro", "Metro L3", 30.0721, 31.2835, 5.0, 0.94, 2),
        ("ST_M11", "Cairo Stadium", "metro", "Metro L3", 30.0731, 31.3171, 5.5, 0.95, 2),
        ("ST_M12", "Heliopolis Square", "metro", "Metro L3", 30.1081, 31.3381, 5.5, 0.94, 2),
        ("ST_M13", "Adly Mansour", "metro", "Metro L3", 30.1469, 31.4214, 6.0, 0.93, 1),
        ("ST_M14", "Shubra El-Kheima", "metro", "Metro L2", 30.1225, 31.2446, 5.0, 0.90, 1),
        ("ST_M15", "Zamalek (Safaa Hegazy)", "metro", "Metro L3", 30.0626, 31.2225, 5.0, 0.95, 2),

        # BRT / Dedicated Rapid Bus Corridors
        ("ST_R01", "BRT Adly Mansour", "brt", "Ring BRT", 30.1455, 31.4190, 7.0, 0.88, 1),
        ("ST_R02", "BRT New Cairo Axis", "brt", "Ring BRT", 30.0450, 31.4350, 8.0, 0.87, 2),
        ("ST_R03", "BRT Maadi Autostrad", "brt", "Ring BRT", 29.9720, 31.2980, 7.5, 0.86, 2),
        ("ST_R04", "BRT Moneeb", "brt", "Ring BRT", 29.9814, 31.2122, 7.5, 0.84, 1),
        ("ST_R05", "BRT Remaya", "brt", "Ring BRT", 29.9942, 31.1325, 8.5, 0.85, 2),
        ("ST_R06", "BRT Mehwar 26 July", "brt", "Ring BRT", 30.0560, 31.1580, 8.0, 0.86, 2),
        ("ST_R07", "BRT Warraq", "brt", "Ring BRT", 30.1080, 31.2090, 8.0, 0.85, 2),

        # CTA / Public Bus Stops
        ("ST_B01", "Tahrir Bus Terminal", "bus", "Bus C1", 30.0458, 31.2335, 10.0, 0.72, 1),
        ("ST_B02", "Ramses Bus Hub", "bus", "Bus C1", 30.0630, 31.2485, 10.0, 0.70, 1),
        ("ST_B03", "Nasr City Makram Ebeid", "bus", "Bus E2", 30.0625, 31.3470, 11.0, 0.74, 2),
        ("ST_B04", "Abbas El-Akkad", "bus", "Bus E2", 30.0580, 31.3350, 11.0, 0.74, 2),
        ("ST_B05", "Fifth Settlement (90th St)", "bus", "Bus E5", 30.0245, 31.4620, 13.0, 0.75, 1),
        ("ST_B06", "Mohandessin Lebanon Sq", "bus", "Bus W3", 30.0575, 31.1960, 10.5, 0.71, 2),
        ("ST_B07", "6th of October Hosary", "bus", "Bus W8", 29.9735, 30.9438, 15.0, 0.73, 1),
        ("ST_B08", "Sheikh Zayed Arkan", "bus", "Bus W8", 30.0175, 30.9980, 14.0, 0.76, 2),
        ("ST_B09", "Maadi Degla", "bus", "Bus S4", 29.9565, 31.2740, 12.0, 0.75, 2),
        ("ST_B10", "Heliopolis Roxy", "bus", "Bus N1", 30.0928, 31.3155, 10.0, 0.73, 2),

        # Microbus Hubs (High frequency, shorter walk, higher traffic/variance)
        ("ST_K01", "Ramses Microbus Stand", "microbus", "Microbus M1", 30.0608, 31.2442, 3.5, 0.68, 1),
        ("ST_K02", "Abdel Moneim Riad", "microbus", "Microbus M2", 30.0496, 31.2314, 3.5, 0.67, 1),
        ("ST_K03", "Giza Square Microbus", "microbus", "Microbus M3", 30.0125, 31.2095, 3.0, 0.66, 1),
        ("ST_K04", "Nasr City Hay El-Asher", "microbus", "Microbus M4", 30.0490, 31.3840, 4.0, 0.69, 2),
        ("ST_K05", "Moneeb Microbus Hub", "microbus", "Microbus M5", 29.9800, 31.2100, 3.5, 0.65, 1),
        ("ST_K06", "Dokki Galaa Bridge", "microbus", "Microbus M6", 30.0398, 31.2165, 4.0, 0.68, 2),
        ("ST_K07", "Roxy Microbus Stop", "microbus", "Microbus M7", 30.0915, 31.3130, 4.0, 0.69, 2),
        ("ST_K08", "Maadi Corniche Stop", "microbus", "Microbus M8", 29.9590, 31.2490, 4.5, 0.70, 2),
        ("ST_K09", "6th October Central", "microbus", "Microbus M9", 29.9720, 30.9460, 5.0, 0.67, 2),
        ("ST_K10", "New Cairo Tagamoa 1", "microbus", "Microbus M10", 30.0320, 31.4250, 5.0, 0.70, 2),

        # Taxi / Ride-hailing Pickup Zones (door-to-door / near user)
        ("ST_T01", "Central Ride Zone", "taxi", "On-Demand", 30.0480, 31.2360, 3.0, 0.80, 1),
        ("ST_T02", "Giza Ride Zone", "taxi", "On-Demand", 30.0220, 31.2050, 3.5, 0.79, 2),
        ("ST_T03", "Nasr City Ride Zone", "taxi", "On-Demand", 30.0600, 31.3400, 3.5, 0.80, 2),
        ("ST_T04", "Maadi Ride Zone", "taxi", "On-Demand", 29.9610, 31.2600, 4.0, 0.81, 2),
        ("ST_T05", "New Cairo Ride Zone", "taxi", "On-Demand", 30.0250, 31.4550, 4.5, 0.81, 2),
        ("ST_T06", "October Ride Zone", "taxi", "On-Demand", 29.9850, 30.9700, 5.0, 0.79, 2),
    ]

    columns = [
        "station_id",
        "station_name",
        "mode",
        "line_name",
        "lat",
        "lon",
        "avg_headway_min",
        "reliability_score",
        "hub_tier",
    ]
    return pd.DataFrame(raw_stations, columns=columns)


def generate_synthetic_trips(
    stations_df: pd.DataFrame,
    n_samples: int = 30000,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate realistic multi-modal trip observations with congestion & delay physics."""
    rng = np.random.default_rng(seed)

    modes_array = np.array(["metro", "bus", "microbus", "brt", "taxi"])
    mode_probs = np.array([0.26, 0.20, 0.24, 0.14, 0.16])
    mode = rng.choice(modes_array, size=n_samples, p=mode_probs)

    origin_lat = np.zeros(n_samples)
    origin_lon = np.zeros(n_samples)
    dest_lat = np.zeros(n_samples)
    dest_lon = np.zeros(n_samples)

    walk_to_station_km = np.zeros(n_samples)
    walk_from_station_km = np.zeros(n_samples)
    base_headway_min = np.zeros(n_samples)
    station_reliability = np.zeros(n_samples)

    # Sample trips anchored around stations of each mode so walking access is realistic (0.1 - 1.8 km)
    for m in modes_array:
        mask = mode == m
        count = int(mask.sum())
        sub = stations_df[stations_df["mode"] == m].reset_index(drop=True)
        n_sub = len(sub)

        orig_idx = rng.integers(0, n_sub, size=count)
        dest_idx = rng.integers(0, n_sub, size=count)
        same = orig_idx == dest_idx
        dest_idx[same] = (dest_idx[same] + rng.integers(1, n_sub, size=int(same.sum()))) % n_sub

        # Realistic last-mile offset (~0.002 to ~0.015 deg -> ~0.2 to ~1.8 km)
        orig_lat = sub.loc[orig_idx, "lat"].to_numpy() + rng.normal(0.0, 0.0065, size=count)
        orig_lon = sub.loc[orig_idx, "lon"].to_numpy() + rng.normal(0.0, 0.0075, size=count)
        d_lat = sub.loc[dest_idx, "lat"].to_numpy() + rng.normal(0.0, 0.0065, size=count)
        d_lon = sub.loc[dest_idx, "lon"].to_numpy() + rng.normal(0.0, 0.0075, size=count)

        origin_lat[mask] = orig_lat
        origin_lon[mask] = orig_lon
        dest_lat[mask] = d_lat
        dest_lon[mask] = d_lon

        s_lat = sub["lat"].to_numpy()[None, :]
        s_lon = sub["lon"].to_numpy()[None, :]

        if m == "taxi":
            walk_to_station_km[mask] = rng.uniform(0.02, 0.18, size=count)
            walk_from_station_km[mask] = rng.uniform(0.02, 0.16, size=count)
            base_headway_min[mask] = rng.uniform(2.0, 6.0, size=count)
            station_reliability[mask] = 0.82
        else:
            d_orig = haversine_km(orig_lat[:, None], orig_lon[:, None], s_lat, s_lon)
            d_dest = haversine_km(d_lat[:, None], d_lon[:, None], s_lat, s_lon)
            min_orig_idx = np.argmin(d_orig, axis=1)
            min_dest_idx = np.argmin(d_dest, axis=1)

            walk_to_station_km[mask] = np.minimum(
                2.2, d_orig[np.arange(count), min_orig_idx]
            )
            walk_from_station_km[mask] = np.minimum(
                2.2, d_dest[np.arange(count), min_dest_idx]
            )
            base_headway_min[mask] = sub["avg_headway_min"].to_numpy()[min_orig_idx]
            station_reliability[mask] = sub["reliability_score"].to_numpy()[min_orig_idx]

    direct_distance_km = np.maximum(
        0.8, haversine_km(origin_lat, origin_lon, dest_lat, dest_lon)
    )

    # Temporal features
    hour_of_day = rng.integers(5, 24, size=n_samples)  # 05:00 to 23:59
    day_of_week = rng.integers(0, 7, size=n_samples)   # 0=Mon ... 6=Sun (Egypt Fri=4, Sat=5)
    is_weekend = np.isin(day_of_week, [4, 5]).astype(int)

    # Morning peak 7-10, afternoon/evening peak 14-18
    is_morning_peak = ((hour_of_day >= 7) & (hour_of_day <= 10) & (is_weekend == 0)).astype(int)
    is_evening_peak = ((hour_of_day >= 14) & (hour_of_day <= 18) & (is_weekend == 0)).astype(int)
    is_rush_hour = ((is_morning_peak == 1) | (is_evening_peak == 1)).astype(int)

    # Weather conditions
    weather_probs = np.array([0.62, 0.18, 0.08, 0.05, 0.07])
    weather = rng.choice(WEATHER_CONDITIONS, size=n_samples, p=weather_probs)

    # Route distance factor (public routes aren't straight lines)
    detour_factor = np.where(
        mode == "metro", 1.22,
        np.where(mode == "brt", 1.26,
        np.where(mode == "bus", 1.35,
        np.where(mode == "microbus", 1.30, 1.18)))
    ) + rng.normal(0.0, 0.04, size=n_samples)
    detour_factor = np.clip(detour_factor, 1.05, 1.65)
    route_distance_km = np.maximum(0.5, direct_distance_km * detour_factor)

    # Number of transfers
    num_transfers = np.zeros(n_samples, dtype=int)
    for i, m in enumerate(mode):
        if m == "taxi":
            num_transfers[i] = 0
        elif m == "metro":
            num_transfers[i] = 1 if (direct_distance_km[i] > 10 and rng.random() < 0.55) else 0
            if direct_distance_km[i] > 20 and rng.random() < 0.25:
                num_transfers[i] = 2
        elif m == "brt":
            num_transfers[i] = 1 if (direct_distance_km[i] > 14 and rng.random() < 0.45) else 0
        else:
            # Bus & microbus often require transfers on medium/long cross-city trips
            if direct_distance_km[i] > 16:
                num_transfers[i] = rng.choice([0, 1, 2], p=[0.20, 0.55, 0.25])
            elif direct_distance_km[i] > 8:
                num_transfers[i] = rng.choice([0, 1], p=[0.50, 0.50])

    num_stops = np.maximum(
        1,
        np.round(
            route_distance_km
            * np.where(mode == "metro", 0.9,
              np.where(mode == "brt", 0.7,
              np.where(mode == "bus", 1.6,
              np.where(mode == "microbus", 1.4, 0.2))))
        ).astype(int),
    )

    # Traffic congestion index (0.1 free flow -> 1.0 gridlock)
    base_congestion = (
        0.25
        + 0.35 * is_morning_peak
        + 0.42 * is_evening_peak
        - 0.14 * is_weekend
        + 0.12 * (weather == "rain").astype(float)
        + 0.08 * (weather == "fog").astype(float)
        + rng.normal(0.0, 0.10, size=n_samples)
    )
    traffic_congestion_idx = np.clip(base_congestion, 0.08, 0.99)

    # Road incident flag (accidents / bottlenecks)
    incident_prob = 0.03 + 0.09 * traffic_congestion_idx + 0.05 * (weather == "rain")
    has_incident = (rng.random(n_samples) < incident_prob).astype(int)

    # Crowding level (0.1 empty -> 1.0 packed)
    crowding_level = np.clip(
        0.30 + 0.40 * is_rush_hour - 0.10 * is_weekend + rng.normal(0, 0.12, n_samples),
        0.10,
        1.00,
    )

    # Nominal scheduled speeds (km/h) under normal operating conditions
    nominal_speed_kmh = np.where(
        mode == "metro", 40.0,
        np.where(mode == "brt", 32.0,
        np.where(mode == "taxi", 29.0,
        np.where(mode == "microbus", 24.0, 20.0)))
    )

    # Congestion sensitivity per mode (Metro is dedicated right-of-way!)
    congestion_sensitivity = np.where(
        mode == "metro", 0.04,
        np.where(mode == "brt", 0.18,
        np.where(mode == "taxi", 0.48,
        np.where(mode == "microbus", 0.54, 0.60)))
    )

    # Excess congestion above baseline (0.28) slows down road vehicles
    excess_congestion = np.maximum(0.0, traffic_congestion_idx - 0.28)
    effective_speed_kmh = nominal_speed_kmh * (
        1.0 - congestion_sensitivity * (excess_congestion ** 1.15)
    )
    effective_speed_kmh = np.maximum(8.5, effective_speed_kmh)

    # Scheduled vs Actual Components
    walk_time_min = estimate_walk_minutes(walk_to_station_km + walk_from_station_km)
    scheduled_wait_min = 0.5 * base_headway_min + num_transfers * 3.0
    scheduled_ride_min = (route_distance_km / nominal_speed_kmh) * 60.0 + num_stops * 0.25
    scheduled_duration_min = walk_time_min + scheduled_wait_min + scheduled_ride_min

    # Delay physics:
    # 1. Wait delay due to headway variance & crowding (full vehicles -> miss first bus/microbus)
    wait_delay_min = (
        base_headway_min * 0.25 * crowding_level * (1.05 - station_reliability)
        + num_transfers * (1.8 * excess_congestion * congestion_sensitivity + 0.9 * crowding_level)
        + rng.gamma(shape=1.2, scale=0.65, size=n_samples) * (1.05 - station_reliability) * 2.2
    )

    # 2. In-vehicle traffic & weather delay
    actual_ride_min = (route_distance_km / effective_speed_kmh) * 60.0 + num_stops * (
        0.25 + 0.18 * crowding_level
    )
    ride_delay_min = np.maximum(0.0, actual_ride_min - scheduled_ride_min)

    # 3. Weather & incident penalties
    weather_penalty_min = (
        (weather == "rain").astype(float) * np.where(mode == "metro", 0.8, 3.8)
        + (weather == "fog").astype(float) * np.where(mode == "metro", 0.4, 2.8)
        + (weather == "hot").astype(float) * np.where(mode == "metro", 0.2, 1.0)
    )
    incident_penalty_min = has_incident * np.where(
        mode == "metro", rng.uniform(1.5, 4.5, n_samples),
        np.where(mode == "brt", rng.uniform(2.5, 7.0, n_samples),
                 rng.uniform(5.0, 14.0, n_samples))
    )

    # Stochastic real-world noise
    noise_min = rng.normal(0.0, 1.4, size=n_samples)

    total_delay_min = np.maximum(
        0.0,
        wait_delay_min + ride_delay_min + weather_penalty_min + incident_penalty_min + noise_min,
    )
    actual_duration_min = np.maximum(
        walk_time_min + 2.0,
        scheduled_duration_min + total_delay_min,
    )
    actual_delay_min = actual_duration_min - scheduled_duration_min
    is_delayed = (actual_delay_min > DELAY_THRESHOLD_MIN).astype(int)

    df = pd.DataFrame(
        {
            "mode": mode,
            "origin_lat": np.round(origin_lat, 5),
            "origin_lon": np.round(origin_lon, 5),
            "dest_lat": np.round(dest_lat, 5),
            "dest_lon": np.round(dest_lon, 5),
            "direct_distance_km": np.round(direct_distance_km, 3),
            "route_distance_km": np.round(route_distance_km, 3),
            "walk_to_station_km": np.round(walk_to_station_km, 3),
            "walk_from_station_km": np.round(walk_from_station_km, 3),
            "base_headway_min": np.round(base_headway_min, 2),
            "station_reliability": np.round(station_reliability, 3),
            "num_transfers": num_transfers,
            "num_stops": num_stops,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "weather": weather,
            "traffic_congestion_idx": np.round(traffic_congestion_idx, 3),
            "crowding_level": np.round(crowding_level, 3),
            "has_incident": has_incident,
            "scheduled_duration_min": np.round(scheduled_duration_min, 2),
            "actual_duration_min": np.round(actual_duration_min, 2),
            "delay_min": np.round(actual_delay_min, 2),
            "is_delayed": is_delayed,
        }
    )
    return df


def generate_and_save_datasets(n_samples: int = 30000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and persist stations and transit trips CSV files."""
    ensure_directories()
    stations_df = build_station_catalog()
    trips_df = generate_synthetic_trips(stations_df, n_samples=n_samples)

    stations_df.to_csv(STATIONS_FILE, index=False)
    trips_df.to_csv(TRIPS_FILE, index=False)
    return stations_df, trips_df


if __name__ == "__main__":
    stations, trips = generate_and_save_datasets()
    print(f"Saved {len(stations)} stations to {STATIONS_FILE}")
    print(f"Saved {len(trips)} trips to {TRIPS_FILE}")
    print("Delay rate:", round(float(trips["is_delayed"].mean()), 4))
    print(trips.groupby("mode")[["actual_duration_min", "delay_min", "is_delayed"]].mean().round(2))
