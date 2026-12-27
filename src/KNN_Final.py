"""
KNN Final v1 (Tuần 5) — Tối ưu KNN sạch tới mốc v2 (không data leakage).

Gồm 3 bước tuần tự trên cùng 5-fold GroupKFold (theo tọa độ X5, X6):
- v0 (Baseline sạch): MinMaxScaler trong từng fold, L2, uniform, mean.
- v1 (Tối ưu mức dễ): So sánh L1/L2, trọng số khoảng cách, mean/weighted median.
- v2 (log1p(X3) + Scaler): Biến đổi log1p cho X3 (MRT) + so sánh MinMax/Standard/Robust.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import DATA_DIR, FEATURES, LAT, LON, MRT, TARGET, prepare_splits

MODELS_DIR = PROJECT_ROOT / "models"
MRT_IDX = FEATURES.index(MRT)
EPS = 1e-8
SCALERS = {
    "minmax": MinMaxScaler,
    "standard": StandardScaler,
    "robust": RobustScaler,
}


def load_cv_data():
    """Đọc dữ liệu gốc, chia Train/Test theo tọa độ và tạo sẵn 5-fold GroupKFold."""
    X_train_df, y_train_s, X_test_df, y_test_s = prepare_splits(source="raw")
    groups = X_train_df.groupby([LAT, LON], sort=True).ngroup().to_numpy()
    X_train = X_train_df.to_numpy(dtype=float)
    y_train = y_train_s.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    y_test = y_test_s.to_numpy(dtype=float)
    folds = list(GroupKFold(n_splits=5).split(X_train, y_train, groups=groups))
    return X_train, y_train, X_test, y_test, y_test_s.index, folds


def preprocess_pair(X_tr, X_q, scaler_name="minmax", log_mrt=False):
    """Áp dụng log1p(X3) (nếu bật) và fit scaler chỉ trên X_tr rồi transform sang X_q."""
    tr = X_tr.copy()
    qu = X_q.copy()
    if log_mrt:
        tr[:, MRT_IDX] = np.log1p(np.maximum(tr[:, MRT_IDX], 0.0))
        qu[:, MRT_IDX] = np.log1p(np.maximum(qu[:, MRT_IDX], 0.0))
    scaler = SCALERS[scaler_name]()
    return scaler.fit_transform(tr), scaler.transform(qu)


def sorted_neighbors(X_tr, y_tr, X_q, metric="l2"):
    """Tính khoảng cách bằng NumPy Broadcasting và sắp xếp hàng xóm tăng dần."""
    diff = X_q[:, np.newaxis, :] - X_tr[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2)) if metric == "l2" else np.sum(np.abs(diff), axis=2)
    order = np.argsort(dists, axis=1, kind="stable")
    return np.take_along_axis(dists, order, axis=1), y_tr[order]


def build_fold_cache(X_train, y_train, folds, scaler_name, log_mrt, metric):
    """Tiền xử lý và tính sẵn hàng xóm cho từng fold (scaler chỉ fit trong fold train)."""
    cache = []
    for tr_idx, va_idx in folds:
        X_tr, X_va = preprocess_pair(X_train[tr_idx], X_train[va_idx], scaler_name, log_mrt)
        sd, sy = sorted_neighbors(X_tr, y_train[tr_idx], X_va, metric)
        cache.append((va_idx, sd, sy))
    return cache


def weighted_median(values, weights):
    """Tính trung vị có trọng số theo từng hàng bằng NumPy."""
    order = np.argsort(values, axis=1, kind="stable")
    v_s = np.take_along_axis(values, order, axis=1)
    w_s = np.take_along_axis(weights, order, axis=1)
    cum_w = np.cumsum(w_s, axis=1)
    idx = np.argmax(cum_w >= 0.5 * cum_w[:, -1:], axis=1)
    return v_s[np.arange(values.shape[0]), idx]


def distance_weights(d, mode):
    if mode == "uniform":
        return np.ones_like(d)
    if mode == "inv_dist":
        return 1.0 / (d + EPS)
    return 1.0 / (d * d + EPS)


def predict_fixed(sd, sy, k, weight_mode="uniform", agg="mean"):
    w = distance_weights(sd[:, :k], weight_mode)
    y_k = sy[:, :k]
    if agg == "median":
        return weighted_median(y_k, w)
    return np.sum(w * y_k, axis=1) / np.sum(w, axis=1)


def score_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def eval_cv(cache, y_train, predict_fn):
    oof = np.empty_like(y_train)
    for va_idx, sd, sy in cache:
        oof[va_idx] = predict_fn(sd, sy)
    return score_metrics(y_train, oof)


def eval_stage_on_test(X_train, y_train, X_test, y_test, scaler_name, log_mrt, metric, predict_fn):
    X_tr, X_te = preprocess_pair(X_train, X_test, scaler_name, log_mrt)
    sd, sy = sorted_neighbors(X_tr, y_train, X_te, metric)
    pred = predict_fn(sd, sy)
    return score_metrics(y_test, pred), pred


def tune_fixed_stage(X_train, y_train, folds, scalers, log_mrt, metrics, weights, aggs, max_k=25):
    """Tìm cấu hình có CV RMSE thấp nhất cho tập siêu tham số cố định K."""
    best = None
    for scaler in scalers:
        for metric in metrics:
            cache = build_fold_cache(X_train, y_train, folds, scaler, log_mrt, metric)
            for weight in weights:
                for agg in aggs:
                    for k in range(1, max_k + 1):
                        m = eval_cv(cache, y_train, lambda sd, sy, k=k, w=weight, a=agg: predict_fixed(sd, sy, k, w, a))
                        if best is None or m["RMSE"] < best["cv"]["RMSE"]:
                            best = {
                                "scaler": scaler, "log_mrt": log_mrt, "metric": metric,
                                "weight": weight, "agg": agg, "k": k, "cv": m,
                            }
    return best


def save_artifact(path, X_train, y_train, scaler_name, log_mrt, config):
    """Fit scaler trên X_train và lưu trọn bộ artifact KNN ra file .joblib."""
    X_tr = X_train.copy()
    if log_mrt:
        X_tr[:, MRT_IDX] = np.log1p(np.maximum(X_tr[:, MRT_IDX], 0.0))
    scaler = SCALERS[scaler_name]()
    X_tr_scaled = scaler.fit_transform(X_tr)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "X_train_scaled": X_tr_scaled,
            "y_train": np.asarray(y_train, dtype=float),
            "config": {"scaler": scaler_name, "log_mrt": log_mrt, "mrt_idx": MRT_IDX, "features": FEATURES, **config},
        },
        out,
    )
    return out


def run_v1():
    X_train, y_train, X_test, y_test, test_index, folds = load_cv_data()
    y_range = float(max(y_train.max(), y_test.max()) - min(y_train.min(), y_test.min()))

    stages = [
        ("v0 (Baseline sạch)", tune_fixed_stage(
            X_train, y_train, folds, ["minmax"], False, ["l2"], ["uniform"], ["mean"]
        )),
        ("v1 (Tối ưu mức dễ)", tune_fixed_stage(
            X_train, y_train, folds, ["minmax"], False, ["l2", "l1"], ["uniform", "inv_dist", "inv_dist_sq"], ["mean", "median"]
        )),
        ("v2 (log1p(X3) + Scaler)", tune_fixed_stage(
            X_train, y_train, folds, ["minmax", "standard", "robust"], True, ["l2", "l1"], ["uniform", "inv_dist", "inv_dist_sq"], ["mean", "median"]
        )),
    ]

    rows = []
    best_pred = None
    best_cv = float("inf")
    for name, cfg in stages:
        fn = lambda sd, sy, c=cfg: predict_fixed(sd, sy, c["k"], c["weight"], c["agg"])
        test_m, pred = eval_stage_on_test(
            X_train, y_train, X_test, y_test, cfg["scaler"], cfg["log_mrt"], cfg["metric"], fn
        )
        if cfg["cv"]["RMSE"] < best_cv:
            best_cv = cfg["cv"]["RMSE"]
            best_pred = pred
        rows.append({
            "Phiên bản": name,
            "Cấu hình": f"{cfg['scaler']}, {cfg['metric'].upper()}, {cfg['weight']}, {cfg['agg']}, K={cfg['k']}",
            "CV_RMSE_[0,1]": cfg["cv"]["RMSE"] / y_range,
            "Test_RMSE_[0,1]": test_m["RMSE"] / y_range,
            "Test_RMSE": test_m["RMSE"],
            "Test_MAE": test_m["MAE"],
        })

    df = pd.DataFrame(rows)
    print("\n=== KNN FINAL (Tối ưu từ v0 đến v2 — RMSE chuẩn hoá [0, 1] & đơn vị gốc 10.000 TWD/ping) ===")
    print(df.round(4).to_string(index=False))

    out_path = DATA_DIR / "y_test_predict_final.txt"
    pd.Series(best_pred, name=TARGET, index=test_index).to_frame().to_csv(out_path, index=False)

    best_cfg = stages[-1][1]
    model_path = save_artifact(
        MODELS_DIR / "knn_final.joblib",
        X_train,
        y_train,
        best_cfg["scaler"],
        best_cfg["log_mrt"],
        {
            "model_type": "fixed",
            "metric": best_cfg["metric"],
            "weight": best_cfg["weight"],
            "agg": best_cfg["agg"],
            "k": best_cfg["k"],
        },
    )
    print(f"\nĐã lưu dự đoán tốt nhất (v2) vào: {out_path}")
    print(f"Đã lưu model KNN Final vào: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    return df, best_cfg


if __name__ == "__main__":
    run_v1()
