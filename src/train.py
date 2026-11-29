"""Đánh giá hồi quy tuyến tính bằng GroupKFold rồi lưu mô hình đã fit."""

from pathlib import Path

import joblib
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from .preprocessing import LAT, LON, prepare_splits


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "linear_regression_v1.joblib"


def train_model():
    """In điểm validation, fit trên toàn bộ Train và trả về mô hình đã lưu."""
    X_train, y_train, _, _ = prepare_splits()
    groups_train = X_train.groupby([LAT, LON]).ngroup()

    # Dùng cùng một bộ fold cho baseline và hồi quy tuyến tính.
    folds = list(GroupKFold(n_splits=5).split(X_train, y_train, groups_train))
    print(f"\nTrain: {len(X_train)} giao dịch, {groups_train.nunique()} nhóm tọa độ")
    for fold_number, (fit_rows, validation_rows) in enumerate(folds, start=1):
        print(f"Fold {fold_number}: fit {len(fit_rows)} | validation {len(validation_rows)}")

    model = LinearRegression()
    candidates = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Linear Regression": model,
    }

    print("\nĐiểm validation ghép từ 5 fold (MAE/RMSE: 10.000 TWD/ping):")
    for name, estimator in candidates.items():
        # Mỗi dòng được dự đoán khi tọa độ của nó thuộc phần validation.
        predictions = cross_val_predict(estimator, X_train, y_train, cv=folds)
        mae = mean_absolute_error(y_train, predictions)
        rmse = mean_squared_error(y_train, predictions) ** 0.5
        r2 = r2_score(y_train, predictions)
        print(f"{name}: MAE={mae:.2f} | RMSE={rmse:.2f} | R²={r2:.3f}")

    # Baseline là mốc so sánh. Mô hình bàn giao dùng đủ sáu đặc trưng.
    model.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nĐã fit trên toàn bộ {len(X_train)} dòng Train và lưu tại {MODEL_PATH}")
    return model


if __name__ == "__main__":
    train_model()
