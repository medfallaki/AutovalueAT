from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"

RAW_DATA_PATH = RAW_DIR / "cars.parquet"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cars_clean.parquet"

DATASET_NAME = "KTHESAT/european-used-cars-100k-sample"

COUNTRY = "AT"
REFERENCE_YEAR = 2026

RANDOM_STATE = 42
TARGET = "price_eur"
