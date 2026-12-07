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
SOURCE_FILES = {
    "raw": "real_estate.csv",
    "normalized": "real_estate_normalized.csv",
}


def prepare_splits(source="raw"):
    """Đọc CSV, lọc dữ liệu và trả về X_train, y_train, X_test, y_test."""

    # 1. Đọc file và chuyển các cột cần dùng sang kiểu số.
    if source not in SOURCE_FILES:
        raise ValueError("source phải là 'raw' hoặc 'normalized'.")

    input_path = DATA_DIR / SOURCE_FILES[source]
    if source == "normalized" and not input_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {input_path}. Chạy python src/normalize_data.py trước."
        )
    input_data = pd.read_csv(input_path)
    data_columns = [*FEATURES, TARGET]
    numeric = input_data[["No", *data_columns]].apply(pd.to_numeric, errors="coerce")

    # 2. Kiểm tra theo thang đo của CSV đầu vào.
    has_finite_values = np.isfinite(numeric).all(axis=1)
    if source == "normalized":
        values = numeric[data_columns]
        valid_rows = has_finite_values & (values.ge(0) & values.le(1)).all(axis=1)
    else:
        # Số cửa hàng gốc phải là số nguyên không âm.
        store_counts = numeric[STORES]
        valid_rows = (
            has_finite_values
            & numeric[DATE].gt(0)
            & numeric[TARGET].gt(0)
            & numeric[AGE].ge(0)
            & numeric[MRT].ge(0)
            & store_counts.ge(0)
            & store_counts.mod(1).eq(0)
            & numeric[LAT].between(-90, 90)
            & numeric[LON].between(-180, 180)
        )

    # 3. Giữ các dòng hợp lệ và bỏ bản sao giống cả thông số lẫn giá.
    # Hai dòng cùng thông số nhưng khác giá vẫn được giữ.
    valid_data = numeric.loc[valid_rows]
    clean_data = valid_data.drop_duplicates(subset=data_columns)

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

    invalid_count = len(input_data) - len(valid_data)
    duplicate_count = len(valid_data) - len(clean_data)

    print(f"Nguồn dữ liệu: {input_path.name}")
    print(f"Số dòng ban đầu: {len(input_data)}")
    print(f"Số dòng không hợp lệ: {invalid_count}")
    print(f"Số dòng trùng bị bỏ: {duplicate_count}")
    print(f"Số dòng giữ lại: {len(clean_data)}")

    return X_train, y_train, X_test, y_test


def export_splits(X_train, y_train, X_test, y_test):
    """Ghi đè bốn file TXT, giữ cùng thứ tự dòng cho X và y."""
    datasets = (
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    )
    for name, features, labels in datasets:
        for prefix, table in (("X", features), ("y", labels.to_frame())):
            output_path = DATA_DIR / f"{prefix}_{name}.txt"
            output_path.write_text(table.to_string(index=False) + "\n", encoding="utf-8")
            print(f"Đã lưu {len(table)} dòng vào {output_path}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Chia Train/Test và ghi đè bốn file TXT.")
    parser.add_argument("--source", choices=SOURCE_FILES, default="normalized")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = prepare_splits(source=args.source)
    for name, features, labels in (
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ):
        # Ghép đặc trưng và giá thật của 5 giao dịch để xem trước.
        preview = pd.concat([features.head(), labels.head()], axis=1)
        locations = features[[LAT, LON]].drop_duplicates()

        print(f"\nTập {name}")
        print(f"Kích thước X: {features.shape}")
        print(f"Kích thước y: {labels.shape}")
        print(f"Số tọa độ khác nhau: {len(locations)}")
        print(preview.to_string(index=False))

    export_splits(X_train, y_train, X_test, y_test)
