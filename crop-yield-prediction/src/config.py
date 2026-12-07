"""Paths, schema, and reproducible modeling settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
RAW = ROOT / os.getenv("YIELD_RAW_CSV", "data/raw/yield_df.csv")
PROCESSED = ROOT / os.getenv("YIELD_PROCESSED_DIR", "data/processed")
MODELS = ROOT / os.getenv("YIELD_MODEL_DIR", "models")
RESULTS = ROOT / os.getenv("YIELD_RESULTS_DIR", "results")
CACHE = PROCESSED / ".cache"
CLEAN = PROCESSED / "yield_features.csv"
MODEL = MODELS / "model.pkl"
METRICS = MODELS / "metrics.json"
FIXTURE = ROOT / "tests/fixtures/yield_sample.csv"
FOCUS_COUNTRY = "India"
TARGET = "hg/ha_yield"
RAIN, PEST, TEMP = "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"
WEATHER = [RAIN, PEST, TEMP]
KEY = ["Area", "Item", "Year"]
LAG = "previous_year_yield"
INTERACTION = "rainfall_x_temperature"
FEATURES = KEY + WEATHER + [LAG, INTERACTION]
MIN_AREA_ROWS = 30
HOLDOUT = 4
FOLDS = 3
SEED = 42
JOBS = 4
GRIDS = {
    "Linear Regression": {},
    "Random Forest": {
        "model__min_samples_leaf": [2, 6],
        "model__max_features": [0.7, 1.0],
    },
    "XGBoost": {"model__max_depth": [3, 6], "model__learning_rate": [0.05, 0.12]},
}
TREE_COUNT = 100
MODEL_PATHS = {
    name: MODELS / (name.lower().replace(" ", "_") + ".pkl") for name in GRIDS
}
GLOBAL_TABLE = RESULTS / "global_metrics.csv"
INDIA_TABLE = RESULTS / "india_metrics.csv"
INDIA_CROPS = RESULTS / "india_errors_by_crop.csv"
IMPORTANCE = {
    name: RESULTS / (name.lower().replace(" ", "_") + "_importance.png")
    for name in ("Random Forest", "XGBoost")
}
INDIA_TREND = RESULTS / "india_yield_trends.png"
COMPARISON = RESULTS / "india_vs_global_by_crop.png"
HG_PER_TONNE = 10_000
