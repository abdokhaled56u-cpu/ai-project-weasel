"""CLI tool for querying the Smart Transit ML Recommender."""

from __future__ import annotations

import argparse
import pandas as pd

from src.recommender import TransitRecommender


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend the fastest and most reliable transit mode & route."
    )
    parser.add_argument("--origin-lat", type=float, default=30.0444, help="Origin latitude")
    parser.add_argument("--origin-lon", type=float, default=31.2357, help="Origin longitude")
    parser.add_argument("--dest-lat", type=float, default=30.0625, help="Destination latitude")
    parser.add_argument("--dest-lon", type=float, default=31.3470, help="Destination longitude")
    parser.add_argument("--hour", type=int, default=8, help="Departure hour (0-23)")
    parser.add_argument("--day", type=int, default=1, help="Day of week (0=Mon..6=Sun)")
    parser.add_argument(
        "--weather",
        type=str,
        default="clear",
        choices=["clear", "cloudy", "rain", "fog", "hot"],
    )
    parser.add_argument("--congestion", type=float, default=0.75, help="Traffic index 0.0-1.0")
    parser.add_argument("--crowding", type=float, default=0.70, help="Crowding level 0.0-1.0")
    parser.add_argument("--incident", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--strategy",
        type=str,
        default="balanced",
        choices=["balanced", "fastest", "most_reliable", "nearest_stop"],
    )
    parser.add_argument("--no-taxi", action="store_true", help="Exclude taxi / ride-hailing")
    args = parser.parse_args()

    recommender = TransitRecommender()
    nearest = recommender.find_nearest_stations(args.origin_lat, args.origin_lon, top_k=5)
    print("\n=== Nearest Transit Stops to Origin ===")
    print(nearest[["station_name", "mode", "line_name", "distance_km", "walk_min"]].to_string(index=False))

    recs = recommender.recommend(
        origin_lat=args.origin_lat,
        origin_lon=args.origin_lon,
        dest_lat=args.dest_lat,
        dest_lon=args.dest_lon,
        hour_of_day=args.hour,
        day_of_week=args.day,
        weather=args.weather,
        traffic_congestion_idx=args.congestion,
        crowding_level=args.crowding,
        has_incident=args.incident,
        strategy=args.strategy,
        include_taxi=not args.no_taxi,
    )

    df = pd.DataFrame([r.to_dict() for r in recs])
    cols = [
        "rank",
        "mode_label",
        "origin_station",
        "dest_station",
        "total_walk_min",
        "predicted_duration_min",
        "predicted_delay_min",
        "on_time_probability",
        "reason",
    ]
    print(f"\n=== Ranked Route Recommendations (Strategy: {args.strategy}) ===")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
