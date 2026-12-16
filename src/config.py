from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = DATA_DIR / "uk_used_cars.csv"
MODEL_PATH = MODELS_DIR / "best_model_pipeline.pkl"
METRICS_PATH = MODELS_DIR / "model_comparison.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
CURRENT_YEAR = 2026

# ---------------------------------------------------------------------------
# Feature groups (معدلة لتطابق أعمدة uk_used_cars.csv)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "car_age",
    "mileage",
    "miles_per_year",
    "tax",
    "mpg",
    "engineSize",
    "efficiency_score",
]
HIGH_CARDINALITY_FEATURES = ["model"]  # target-encoded (~195 unique car models)
LOW_CARDINALITY_FEATURES = ["brand", "transmission", "fuelType", "is_luxury"]

TARGET = "price"

# ---------------------------------------------------------------------------
# Domain knowledge: luxury brand list
# ---------------------------------------------------------------------------
LUXURY_BRANDS = {
    "audi",
    "bmw",
    "mercedes",
    "jaguar",
    "land rover",
    "volvo",
    "porsche",
    "lexus",
}

# ---------------------------------------------------------------------------
# Outlier treatment
# ---------------------------------------------------------------------------
OUTLIER_IQR_MULTIPLIER = 1.5
OUTLIER_COLUMNS = ["price", "mileage", "mpg"]