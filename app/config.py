"""Cấu hình đường dẫn và thông số dùng chung cho ứng dụng web."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"

RAW_CSV = DATA_DIR / "real_estate.csv"
NORM_CSV = DATA_DIR / "real_estate_normalized.csv"

KNN_FINAL_MODEL = MODELS_DIR / "knn_final.joblib"
RMSE_OPT_MODEL = MODELS_DIR / "knn_rmse_optimized.joblib"

PYTHON_BIN = sys.executable

HOST = "127.0.0.1"
PORT = 8000

FEATURE_SPECS = [
    {"key": "x1", "col": "X1 transaction date", "label": "X1 — Ngày giao dịch (năm thập phân)", "step": "0.001", "example": 2013.25},
    {"key": "x2", "col": "X2 house age", "label": "X2 — Tuổi nhà (năm)", "step": "0.1", "example": 13.3},
    {"key": "x3", "col": "X3 distance to the nearest MRT station", "label": "X3 — Khoảng cách tới ga MRT (m)", "step": "0.1", "example": 561.98},
    {"key": "x4", "col": "X4 number of convenience stores", "label": "X4 — Số cửa hàng tiện lợi", "step": "1", "example": 5},
    {"key": "x5", "col": "X5 latitude", "label": "X5 — Vĩ độ (latitude)", "step": "0.00001", "example": 24.98746},
    {"key": "x6", "col": "X6 longitude", "label": "X6 — Kinh độ (longitude)", "step": "0.00001", "example": 121.54391},
]

TARGET_COL = "Y house price of unit area"
