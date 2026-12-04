"""Interactive Streamlit dashboard for the Smart Transit ML Graduation Project."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import DELAY_MODEL_FILE, ETA_MODEL_FILE, FIGURES_DIR, METRICS_FILE
from src.recommender import TransitRecommender
from src.train import train_all

st.set_page_config(
    page_title="Smart Transit ML - Fastest & Most Reliable Route",
    page_icon="🚇",
    layout="wide",
)

LOCATION_PRESETS = {
    "Tahrir Square (Downtown)": (30.0444, 31.2357),
    "Ramses Station": (30.0619, 31.2461),
    "Nasr City (Makram Ebeid)": (30.0625, 31.3470),
    "Heliopolis (Roxy)": (30.0928, 31.3155),
    "Maadi (Sarayat)": (29.9602, 31.2577),
    "Dokki Square": (30.0385, 31.2121),
    "Giza Square": (30.0106, 31.2068),
    "Fifth Settlement (New Cairo)": (30.0245, 31.4620),
    "6th of October (Hosary)": (29.9735, 30.9438),
    "Shubra El-Kheima": (30.1225, 31.2446),
    "Custom Coordinates": None,
}

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday (Weekend)",
    "Saturday (Weekend)",
    "Sunday",
]


@st.cache_resource
def load_recommender() -> TransitRecommender:
    if not (ETA_MODEL_FILE.exists() and DELAY_MODEL_FILE.exists()):
        with st.spinner("Training ML models for first-time setup..."):
            train_all()
    try:
        return TransitRecommender()
    except Exception:
        with st.spinner("Re-training ML models for current environment..."):
            train_all()
        return TransitRecommender()


@st.cache_data
def load_metrics() -> dict | None:
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


recommender = load_recommender()
metrics = load_metrics()

st.title("🚇 Smart Urban Transit & Fastest-Route ML System")
st.caption(
    "Graduation Project Demo — Predicts real-time arrival duration & delay risk across Metro, BRT, Bus, Microbus, Taxi, and Walking to recommend the fastest, most reliable option."
)

# Sidebar controls
st.sidebar.header("Trip & Context Settings")

orig_choice = st.sidebar.selectbox(
    "Origin Location", list(LOCATION_PRESETS.keys()), index=0
)
if LOCATION_PRESETS[orig_choice] is None:
    orig_lat = st.sidebar.number_input("Origin Latitude", value=30.0444, format="%.5f")
    orig_lon = st.sidebar.number_input("Origin Longitude", value=31.2357, format="%.5f")
else:
    orig_lat, orig_lon = LOCATION_PRESETS[orig_choice]

dest_choice = st.sidebar.selectbox(
    "Destination Location", list(LOCATION_PRESETS.keys()), index=2
)
if LOCATION_PRESETS[dest_choice] is None:
    dest_lat = st.sidebar.number_input("Destination Latitude", value=30.0625, format="%.5f")
    dest_lon = st.sidebar.number_input("Destination Longitude", value=31.3470, format="%.5f")
else:
    dest_lat, dest_lon = LOCATION_PRESETS[dest_choice]

hour_of_day = st.sidebar.slider("Departure Hour (24h)", min_value=5, max_value=23, value=8)
day_label = st.sidebar.selectbox("Day of Week", DAY_NAMES, index=1)
day_of_week = DAY_NAMES.index(day_label)

weather = st.sidebar.selectbox(
    "Weather Condition", ["clear", "cloudy", "rain", "fog", "hot"], index=0
)
traffic_congestion = st.sidebar.slider(
    "Traffic Congestion Index", min_value=0.10, max_value=0.98, value=0.75, step=0.05
)
crowding_level = st.sidebar.slider(
    "Passenger Crowding Level", min_value=0.10, max_value=1.00, value=0.65, step=0.05
)
has_incident = int(st.sidebar.checkbox("Active Road Incident / Bottleneck", value=False))
include_taxi = st.sidebar.checkbox("Include Taxi / Ride-Hailing", value=False)
strategy = st.sidebar.selectbox(
    "Optimization Strategy",
    ["balanced", "fastest", "most_reliable", "nearest_stop"],
    index=0,
    help="balanced: speed + low delay risk | fastest: shortest ETA | most_reliable: highest on-time % | nearest_stop: minimal walking",
)

tab_route, tab_models = st.tabs(["🧭 Route & Transport Recommender", "📊 ML Model Benchmarks & Analytics"])

with tab_route:
    if orig_lat == dest_lat and orig_lon == dest_lon:
        st.warning("Origin and destination coordinates are identical. Please select different locations.")
    else:
        recs = recommender.recommend(
            origin_lat=orig_lat,
            origin_lon=orig_lon,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            weather=weather,
            traffic_congestion_idx=traffic_congestion,
            crowding_level=crowding_level,
            has_incident=has_incident,
            strategy=strategy,
            include_taxi=include_taxi,
        )

        best = recs[0]
        st.success(f"**Recommended Transport:** {best.mode_label} ({best.line_name}) — {best.reason}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Total Time", f"{best.predicted_duration_min:.1f} min")
        c2.metric("Expected Delay", f"{best.predicted_delay_min:.1f} min")
        c3.metric("On-Time Probability", f"{best.on_time_probability * 100:.1f}%")
        c4.metric("Total Walking", f"{best.total_walk_min:.1f} min")

        st.markdown(
            f"**Boarding Stop:** `{best.origin_station}` ({best.walk_to_station_km:.2f} km walk) "
            f"→ **Exit Stop:** `{best.dest_station}` ({best.walk_from_station_km:.2f} km walk) "
            f"| **Transfers:** `{best.num_transfers}`"
        )

        st.subheader("All Transport Options Compared")
        recs_df = pd.DataFrame([r.to_dict() for r in recs])
        display_df = recs_df[
            [
                "rank",
                "mode_label",
                "origin_station",
                "dest_station",
                "total_walk_min",
                "predicted_duration_min",
                "predicted_delay_min",
                "on_time_probability",
                "num_transfers",
                "reason",
            ]
        ].copy()
        display_df["on_time_probability"] = (display_df["on_time_probability"] * 100).round(1).astype(str) + "%"
        display_df.columns = [
            "Rank",
            "Mode",
            "Nearest Boarding Stop",
            "Nearest Exit Stop",
            "Walk (min)",
            "Predicted ETA (min)",
            "Expected Delay (min)",
            "On-Time %",
            "Transfers",
            "Explanation",
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.subheader("Time vs Delay Breakdown by Mode")
        chart_df = recs_df.set_index("mode_label")[["predicted_duration_min", "predicted_delay_min"]]
        chart_df.columns = ["Predicted ETA (min)", "Expected Delay (min)"]
        st.bar_chart(chart_df)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Nearest Stops to Origin")
            nearest_df = recommender.find_nearest_stations(orig_lat, orig_lon, top_k=5)
            st.dataframe(
                nearest_df[["station_name", "mode", "line_name", "distance_km", "walk_min"]],
                use_container_width=True,
                hide_index=True,
            )

        with col_right:
            st.subheader("Origin, Destination & Recommended Stops Map")
            map_points = pd.DataFrame(
                [
                    {"lat": orig_lat, "lon": orig_lon},
                    {"lat": dest_lat, "lon": dest_lon},
                    {"lat": best.origin_station_lat, "lon": best.origin_station_lon},
                    {"lat": best.dest_station_lat, "lon": best.dest_station_lon},
                ]
            )
            st.map(map_points, zoom=11)

with tab_models:
    if metrics is None:
        st.info("Run `python -m src.train` first to generate model benchmarks and plots.")
    else:
        st.subheader("Trained Models Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Trips", f"{metrics['dataset_rows']:,}")
        m2.metric("Best ETA Regressor", metrics["best_eta_model"])
        m3.metric("Best Delay Classifier", metrics["best_delay_model"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**ETA Duration Regression Benchmarks**")
            st.dataframe(pd.DataFrame(metrics["eta_benchmarks"]), use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("**Delay Risk Classification Benchmarks**")
            st.dataframe(pd.DataFrame(metrics["delay_benchmarks"]), use_container_width=True, hide_index=True)

        st.markdown("**Diagnostic & Feature Importance Figures**")
        fig_files = [
            ("Model Comparison", FIGURES_DIR / "model_comparison.png"),
            ("ETA Diagnostics", FIGURES_DIR / "eta_diagnostics.png"),
            ("Delay Classifier Diagnostics", FIGURES_DIR / "delay_classifier_diagnostics.png"),
            ("Feature Importance", FIGURES_DIR / "feature_importance.png"),
            ("Delay by Hour & Mode", FIGURES_DIR / "delay_by_hour_mode.png"),
        ]
        for title, path in fig_files:
            if path.exists():
                st.image(str(path), caption=title, use_container_width=True)
