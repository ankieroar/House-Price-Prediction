"""Nạp 2 model .joblib, dự đoán giá nhà và đối chiếu tỉ lệ đúng với giá thật."""

import random
import sys

import joblib
import numpy as np
import pandas as pd

from app.config import (
    FEATURE_SPECS,
    KNN_FINAL_MODEL,
    PROJECT_ROOT,
    RAW_CSV,
    RMSE_OPT_MODEL,
    TARGET_COL,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.KNN_Final import predict_fixed, sorted_neighbors
from src.preprocessing import prepare_splits


def _load_raw_minmax() -> tuple[np.ndarray, np.ndarray, float, float]:
    """Đọc min/max của 6 đặc trưng và Y từ real_estate.csv (khớp normalize_data.py)."""
    df = pd.read_csv(RAW_CSV)
    feature_cols = [f["col"] for f in FEATURE_SPECS]
    x_min = df[feature_cols].min().to_numpy(dtype=float)
    x_max = df[feature_cols].max().to_numpy(dtype=float)
    y_min = float(df[TARGET_COL].min())
    y_max = float(df[TARGET_COL].max())
    return x_min, x_max, y_min, y_max


def _predict_knn_final(x_raw: np.ndarray) -> dict:
    if not KNN_FINAL_MODEL.is_file():
        return {"available": False, "error": "Chưa có models/knn_final.joblib. Hãy chạy huấn luyện KNN Final trước."}

    artifact = joblib.load(KNN_FINAL_MODEL)
    cfg = artifact["config"]
    x_q = x_raw.copy()
    if cfg.get("log_mrt"):
        mrt_idx = int(cfg["mrt_idx"])
        x_q[:, mrt_idx] = np.log1p(np.maximum(x_q[:, mrt_idx], 0.0))

    x_scaled = artifact["scaler"].transform(x_q)
    sd, sy = sorted_neighbors(artifact["X_train_scaled"], artifact["y_train"], x_scaled, cfg["metric"])
    pred = float(predict_fixed(sd, sy, int(cfg["k"]), cfg["weight"], cfg["agg"])[0])
    return {
        "available": True,
        "name": "KNN Final (Tuần 5)",
        "predicted_price": round(pred, 2),
        "config_summary": f"{cfg['scaler']}, {cfg['metric'].upper()}, {cfg['weight']}, {cfg['agg']}, K={cfg['k']}",
    }


def _predict_rmse_optimized(x_raw: np.ndarray) -> dict:
    if not RMSE_OPT_MODEL.is_file():
        return {"available": False, "error": "Chưa có models/knn_rmse_optimized.joblib. Hãy chạy RMSE Optimized trước."}

    artifact = joblib.load(RMSE_OPT_MODEL)
    cfg = artifact["config"]
    x_min, x_max, y_min, y_max = _load_raw_minmax()

    span = np.where((x_max - x_min) < 1e-12, 1.0, x_max - x_min)
    x_scaled = (x_raw - x_min) / span

    sd, sy = sorted_neighbors(
        artifact["X_train_scaled"],
        artifact["y_train_scaled"],
        x_scaled,
        cfg.get("metric", "l2"),
    )
    pred_norm = float(predict_fixed(sd, sy, int(cfg["k"]), "uniform", "mean")[0])
    pred_real = y_min + pred_norm * (y_max - y_min)
    return {
        "available": True,
        "name": "RMSE Optimized (Tuần 4)",
        "predicted_price": round(pred_real, 2),
        "predicted_norm": round(pred_norm, 4),
        "config_summary": f"MinMax [0,1], L2, uniform, mean, K={cfg['k']}",
    }


def _attach_comparison(result: dict, actual_price: float | None) -> dict:
    if not result.get("available") or actual_price is None:
        return result

    pred = result["predicted_price"]
    diff = pred - actual_price
    abs_err = abs(diff)
    ape_pct = (abs_err / actual_price) * 100.0
    accuracy_pct = max(0.0, 100.0 - ape_pct)

    result["comparison"] = {
        "actual_price": round(actual_price, 2),
        "diff": round(diff, 2),
        "abs_error": round(abs_err, 2),
        "error_pct": round(ape_pct, 2),
        "accuracy_pct": round(accuracy_pct, 2),
    }
    return result


def parse_and_predict(payload: dict) -> dict:
    """Kiểm tra dữ liệu người dùng nhập, dự đoán bằng 2 model và đối chiếu nếu có giá thật."""
    values = []
    for spec in FEATURE_SPECS:
        raw_val = payload.get(spec["key"])
        if raw_val is None or str(raw_val).strip() == "":
            raise ValueError(f"Thiếu giá trị cho trường {spec['label']}.")
        try:
            num = float(raw_val)
        except ValueError as exc:
            raise ValueError(f"Giá trị không hợp lệ ở trường {spec['label']}.") from exc
        if not np.isfinite(num):
            raise ValueError(f"Giá trị phải là số hữu hạn ở trường {spec['label']}.")
        values.append(num)

    if values[1] < 0 or values[2] < 0 or values[3] < 0:
        raise ValueError("Tuổi nhà (X2), khoảng cách MRT (X3) và số cửa hàng (X4) không được âm.")

    actual_raw = payload.get("actual_price")
    actual_price: float | None = None
    if actual_raw is not None and str(actual_raw).strip() != "":
        try:
            actual_price = float(actual_raw)
        except ValueError as exc:
            raise ValueError("Giá thực tế phải là số hợp lệ.") from exc
        if not np.isfinite(actual_price) or actual_price <= 0:
            raise ValueError("Giá thực tế phải lớn hơn 0.")

    x_raw = np.array([values], dtype=float)
    res_final = _attach_comparison(_predict_knn_final(x_raw), actual_price)
    res_rmse = _attach_comparison(_predict_rmse_optimized(x_raw), actual_price)

    closer_model = None
    if actual_price is not None and res_final.get("available") and res_rmse.get("available"):
        err_f = res_final["comparison"]["abs_error"]
        err_r = res_rmse["comparison"]["abs_error"]
        if err_f < err_r:
            closer_model = "knn_final"
        elif err_r < err_f:
            closer_model = "rmse_optimized"
        else:
            closer_model = "tie"

    return {
        "actual_price": round(actual_price, 2) if actual_price is not None else None,
        "knn_final": res_final,
        "rmse_optimized": res_rmse,
        "closer_model": closer_model,
    }


def get_random_test_sample() -> dict:
    """Lấy ngẫu nhiên 1 giao dịch từ tập Test (dữ liệu gốc) để điền nhanh form demo."""
    _, _, X_test, y_test = prepare_splits(source="raw")
    pos = random.randrange(len(X_test))
    row = X_test.iloc[pos]
    sample = {spec["key"]: round(float(row[spec["col"]]), 5) for spec in FEATURE_SPECS}
    sample["actual_price"] = round(float(y_test.iloc[pos]), 2)
    sample["row_index"] = int(X_test.index[pos])
    return sample
