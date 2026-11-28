from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# Tìm thư mục data ở thư mục gốc của dự án.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DATE = "X1 transaction date"
AGE = "X2 house age"
MRT = "X3 distance to the nearest MRT station"
STORES = "X4 number of convenience stores"
LAT = "X5 latitude"
LON = "X6 longitude"
TARGET = "Y house price of unit area"

FEATURES = [DATE, AGE, MRT, STORES, LAT, LON]


def prepare_splits():
    """Đọc CSV, lọc dữ liệu và trả về X_train, y_train, X_test, y_test."""

    # 1. Đọc file và chuyển các cột cần dùng sang kiểu số.
    raw = pd.read_csv(DATA_DIR / "real_estate.csv")
    columns = ["No", *FEATURES, TARGET]

    # Giá trị không chuyển được sang số sẽ thành NaN.
    numeric = raw[columns].apply(pd.to_numeric, errors="coerce")

    # 2. Kiểm tra từng nhóm điều kiện.
    # Mỗi biến bên dưới là một dãy True/False, mỗi giá trị ứng với một dòng.
    has_finite_values = np.isfinite(numeric).all(axis=1)
    has_valid_date = numeric[DATE].gt(0)
    has_valid_price = numeric[TARGET].gt(0)

    has_valid_age = numeric[AGE].ge(0)
    has_valid_distance = numeric[MRT].ge(0)

    # Số cửa hàng phải từ 0 trở lên và chia cho 1 dư 0.
    store_counts = numeric[STORES]
    has_valid_store_count = store_counts.ge(0) & store_counts.mod(1).eq(0)

    has_valid_latitude = numeric[LAT].between(-90, 90)
    has_valid_longitude = numeric[LON].between(-180, 180)

    # Dấu & kết hợp các điều kiện theo từng dòng.
    valid_rows = (
        has_finite_values
        & has_valid_date
        & has_valid_price
        & has_valid_age
        & has_valid_distance
        & has_valid_store_count
        & has_valid_latitude
        & has_valid_longitude
    )

    # 3. Giữ các dòng hợp lệ và bỏ bản sao giống cả thông số lẫn giá.
    # Hai dòng cùng thông số nhưng khác giá vẫn được giữ.
    valid_data = numeric.loc[valid_rows]
    clean_data = valid_data.drop_duplicates(subset=[*FEATURES, TARGET])

    if clean_data["No"].duplicated().any():
        raise ValueError("Có các dòng trùng số thứ tự No sau khi lọc.")

    # 4. Tách thông số đầu vào X và nhãn giá y.
    X = clean_data[FEATURES]
    y = clean_data[TARGET]

    # 5. Mỗi cặp vĩ độ và kinh độ được gán một mã nhóm.
    # Các dòng có cùng tọa độ sẽ cùng vào train hoặc cùng vào test.
    location_groups = clean_data.groupby([LAT, LON], sort=True).ngroup()

    # test_size=0.2 lấy khoảng 20% số nhóm tọa độ cho tập test.
    # random_state=42 giúp lặp lại cách chia khi dữ liệu đầu vào giữ nguyên.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, groups=location_groups)
    )

    # iloc chọn dòng theo vị trí mà splitter trả về.
    X_train = X.iloc[train_indices]
    y_train = y.iloc[train_indices]
    X_test = X.iloc[test_indices]
    y_test = y.iloc[test_indices]

    # 6. Kiểm tra hai tập không trùng nhóm và tổng số dòng vẫn đầy đủ.
    train_groups = set(location_groups.iloc[train_indices])
    test_groups = set(location_groups.iloc[test_indices])

    assert train_groups.isdisjoint(test_groups)
    assert len(X_train) + len(X_test) == len(clean_data)

    invalid_count = len(raw) - len(valid_data)
    duplicate_count = len(valid_data) - len(clean_data)

    print(f"Số dòng ban đầu: {len(raw)}")
    print(f"Số dòng không hợp lệ: {invalid_count}")
    print(f"Số dòng trùng bị bỏ: {duplicate_count}")
    print(f"Số dòng giữ lại: {len(clean_data)}")

    return X_train, y_train, X_test, y_test


# Phần này chạy khi bạn chạy trực tiếp file Python.
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = prepare_splits()

    datasets = [
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ]

    for name, features, labels in datasets:
        # Ghép 6 cột thông số và cột giá thật của cùng giao dịch.
        full_table = pd.concat([features, labels], axis=1)
        locations = features[[LAT, LON]].drop_duplicates()

        # Terminal chỉ in thông tin tóm tắt và 5 dòng đầu.
        print(f"\nTập {name}")
        print(f"Kích thước X: {features.shape}")
        print(f"Kích thước y: {labels.shape}")
        print(f"Số tọa độ khác nhau: {len(locations)}")
        print(full_table.head().to_string(index=False))

        # Ghi toàn bộ bảng vào train.txt hoặc test.txt.
        output_path = DATA_DIR / f"{name}.txt"
        output_path.write_text(
            full_table.to_string(index=False) + "\n",
            encoding="utf-8",
        )
        print(f"Đã lưu {len(full_table)} dòng vào {output_path}")
