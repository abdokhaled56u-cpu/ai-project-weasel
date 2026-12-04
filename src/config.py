"""Configuration constants and paths for the Smart Transit ML project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

STATIONS_FILE = RAW_DATA_DIR / "stations.csv"
TRIPS_FILE = RAW_DATA_DIR / "transit_trips.csv"
METRICS_FILE = REPORTS_DIR / "metrics_summary.json"

ETA_MODEL_FILE = MODELS_DIR / "eta_duration_model.joblib"
DELAY_MODEL_FILE = MODELS_DIR / "delay_risk_model.joblib"

RANDOM_STATE = 42
DELAY_THRESHOLD_MIN = 5.0  # Trip is considered significantly delayed if delay > 5 minutes

TRANSPORT_MODES = [
    "metro",
    "bus",
    "microbus",
    "brt",
    "taxi",
]

WEATHER_CONDITIONS = [
    "clear",
    "cloudy",
    "rain",
    "fog",
    "hot",
]


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
