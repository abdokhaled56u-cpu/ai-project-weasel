"""End-to-end unit and integration tests for the Smart Transit ML pipeline."""

from __future__ import annotations

import unittest

from src.config import DELAY_MODEL_FILE, ETA_MODEL_FILE, METRICS_FILE, STATIONS_FILE, TRIPS_FILE
from src.geo_utils import estimate_walk_minutes, haversine_km
from src.recommender import TransitRecommender


class TestSmartTransitML(unittest.TestCase):
    def test_artifacts_exist(self) -> None:
        self.assertTrue(STATIONS_FILE.exists(), "stations.csv missing")
        self.assertTrue(TRIPS_FILE.exists(), "transit_trips.csv missing")
        self.assertTrue(ETA_MODEL_FILE.exists(), "eta_duration_model.joblib missing")
        self.assertTrue(DELAY_MODEL_FILE.exists(), "delay_risk_model.joblib missing")
        self.assertTrue(METRICS_FILE.exists(), "metrics_summary.json missing")

    def test_geo_utils(self) -> None:
        # Tahrir to Ramses is roughly ~2.1-2.3 km
        dist = float(haversine_km(30.0444, 31.2357, 30.0619, 31.2461))
        self.assertGreater(dist, 1.5)
        self.assertLess(dist, 3.0)
        walk_min = float(estimate_walk_minutes(dist))
        self.assertGreater(walk_min, 15.0)

    def test_recommender_rush_hour_vs_short_walk(self) -> None:
        rec = TransitRecommender()

        # Medium-long trip in heavy rush hour (Tahrir -> Nasr City)
        rush_recs = rec.recommend(
            origin_lat=30.0444,
            origin_lon=31.2357,
            dest_lat=30.0625,
            dest_lon=31.3470,
            hour_of_day=16,
            day_of_week=2,
            weather="rain",
            traffic_congestion_idx=0.88,
            crowding_level=0.80,
            has_incident=1,
            strategy="balanced",
        )
        self.assertGreaterEqual(len(rush_recs), 4)
        self.assertEqual(rush_recs[0].rank, 1)
        self.assertTrue(rush_recs[0].is_recommended)
        for item in rush_recs:
            self.assertGreater(item.predicted_duration_min, 0.0)
            self.assertGreaterEqual(item.delay_probability, 0.0)
            self.assertLessEqual(item.delay_probability, 1.0)

        # Very short trip (~1.2 km) should include walking option
        short_recs = rec.recommend(
            origin_lat=30.0444,
            origin_lon=31.2357,
            dest_lat=30.0524,
            dest_lon=31.2468,
            hour_of_day=11,
            day_of_week=1,
            strategy="balanced",
        )
        modes = {r.mode for r in short_recs}
        self.assertIn("walk", modes)

    def test_nearest_stations(self) -> None:
        rec = TransitRecommender()
        nearest = rec.find_nearest_stations(30.0444, 31.2357, top_k=3)
        self.assertEqual(len(nearest), 3)
        self.assertTrue(nearest["distance_km"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
