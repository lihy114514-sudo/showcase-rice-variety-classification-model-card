from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 5318
TEST_SIZE = 0.20
TARGET = "variety"
EXPECTED_ROWS = 3_810
FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
]

UCI_URL = "https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip"
ARCHIVE_NAME = "rice_cammeo_osmancik.zip"
ARFF_NAME = "Rice_Cammeo_Osmancik.arff"
LICENCE = "CC BY 4.0"
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik"
