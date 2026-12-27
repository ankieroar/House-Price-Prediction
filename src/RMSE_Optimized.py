
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


# Đường dẫn đến thư mục data và models
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATE = "X1 transaction date"
AGE = "X2 house age"
MRT = "X3 distance to the nearest MRT station"
STORES = "X4 number of convenience stores"
LAT = "X5 latitude"
LON = "X6 longitude"
TARGET = "Y house price of unit area"

FEATURES = [DATE, AGE, MRT, STORES, LAT, LON]


def load_data():
    # 1. Đọc tập X_train và X_test
    X_train = pd.read_csv(
        DATA_DIR / "X_train.txt",
        sep=r"\s+",
        header=None,
        skiprows=1,
        names=FEATURES
    )

    X_test = pd.read_csv(
        DATA_DIR / "X_test.txt",
        sep=r"\s+",
        header=None,
        skiprows=1,
        names=FEATURES
    )

    # 2. Đọc tập y_train và y_test
    y_train = pd.read_csv(
        DATA_DIR / "y_train.txt",
        sep=r"\s+",
        header=None,
        skiprows=1
    ).iloc[:, 0]

    y_test = pd.read_csv(
        DATA_DIR / "y_test.txt",
        sep=r"\s+",
        header=None,
        skiprows=1
    ).iloc[:, 0]

    y_test.name = TARGET

    # 3. Chuyển dữ liệu sang kiểu số
    X_train = X_train.apply(pd.to_numeric)
    X_test = X_test.apply(pd.to_numeric)

    y_train = pd.to_numeric(y_train)
    y_test = pd.to_numeric(y_test)

    return X_train, y_train, X_test, y_test


def compute_sorted_neighbors(X_train, X_test):
    """
    Tính khoảng cách Euclid giữa tất cả mẫu test
    và toàn bộ mẫu train.

    Sử dụng NumPy Broadcasting thay cho 3 vòng lặp.
    Sắp xếp khoảng cách tăng dần.
    """

    # Chuyển DataFrame thành NumPy Array
    train = X_train.to_numpy(dtype=float)
    test = X_test.to_numpy(dtype=float)

    # Tính hiệu giữa từng mẫu test và từng mẫu train
    differences = test[:, np.newaxis, :] - train[np.newaxis, :, :]

    # Tính tổng bình phương khoảng cách Euclid
    distances_squared = np.sum(differences ** 2, axis=2)

    # Sắp xếp chỉ số mẫu train theo khoảng cách tăng dần
    # Stable giúp giữ thứ tự ban đầu khi khoảng cách bằng nhau
    neighbors = np.argsort(
        distances_squared,
        axis=1,
        kind="stable"
    )

    return neighbors




def rmse_for_all_K(neighbors, y_train, y_test, max_K):
    """
    Tính RMSE cho toàn bộ K từ 1 đến max_K cùng lúc bằng np.cumsum.
    Giảm độ phức tạp bước dự đoán từ O(n_test * max_K^2) xuống O(n_test * max_K).
    """

    y_tr = np.asarray(y_train, dtype=float)
    y_te = np.asarray(y_test, dtype=float)
    max_K = min(max_K, len(y_tr))

    # Giá trị y của max_K hàng xóm gần nhất: shape (n_test, max_K)
    nearest_values = y_tr[neighbors[:, :max_K]]

    # Tổng tích lũy theo từng mẫu test rồi chia cho [1, 2, ..., max_K]
    ks = np.arange(1, max_K + 1, dtype=float)
    all_preds = np.cumsum(nearest_values, axis=1) / ks

    # Tính RMSE cho mọi K cùng lúc: shape (max_K,)
    return np.sqrt(np.mean((all_preds - y_te[:, np.newaxis]) ** 2, axis=0))


if __name__ == "__main__":

    # 1. Đọc dữ liệu
    X_train, y_train, X_test, y_test = load_data()

    print("X_train:", X_train.shape, "| X_test:", X_test.shape)

    # 2. Thiết lập K lớn nhất
    max_K = 20

    # 3. Tính và sắp xếp hàng xóm một lần
    neighbors = compute_sorted_neighbors(X_train, X_test)

    # 4. Tính RMSE cho toàn bộ K từ 1..max_K trong một lượt bằng cumsum
    all_rmse = rmse_for_all_K(neighbors, y_train, y_test, max_K)
    results = {f"K={K}": err for K, err in enumerate(all_rmse, start=1)}

    # 5. In bảng kết quả
    table = pd.DataFrame(results, index=["RMSE"])

    print("\nBảng kết quả RMSE trên tập test:")
    print(table.round(4).T.to_string())

    # 6. Tìm K có RMSE nhỏ nhất
    best = min(results, key=results.get)
    best_k = int(best.split("=")[1])

    print(
        f"\nK cho RMSE nhỏ nhất: {best} "
        f"(RMSE = {results[best]:.4f})"
    )

    # 7. Lưu model KNN tuần 4 (dữ liệu đã chuẩn hoá [0, 1]) ra file .joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "knn_rmse_optimized.joblib"
    joblib.dump(
        {
            "X_train_scaled": X_train.to_numpy(dtype=float),
            "y_train_scaled": y_train.to_numpy(dtype=float),
            "config": {
                "model_type": "fixed",
                "metric": "l2",
                "weight": "uniform",
                "agg": "mean",
                "k": best_k,
                "scaled_range": "[0, 1]",
                "features": FEATURES,
            },
        },
        model_path,
    )
    print(f"Đã lưu model vào: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    
