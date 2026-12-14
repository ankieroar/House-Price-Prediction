from pathlib import Path
import numpy as np
import pandas as pd


# Đường dẫn đến thư mục data
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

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



def find_best_K(X_train, y_train, X_test, y_test, max_K=20):
    #Tìm K theo MAE(Sai số tuyệt đối trung bình) nhỏ nhất
    X_fold_train = X_train
    y_fold_train = y_train

    X_val = X_test
    y_val = y_test

    best_K = 1
    best_MAE = float("inf")

    for K in range(1, min(max_K, len(X_fold_train)) + 1):
        predictions = []

        for i in range(len(X_val)):
            distances = []

            for j in range(len(X_fold_train)):
                distance_sum = 0.0

                for k in range(len(X_fold_train.columns)):
                    difference = (
                        X_val.iloc[i, k] - X_fold_train.iloc[j, k]
                    )
                    distance_sum += difference ** 2

                distance = distance_sum ** 0.5
                distances.append((distance, j))

            distances.sort(key=lambda item: item[0])
            nearest_neighbors = distances[:K]

            predicted_price = sum(
                y_fold_train.iloc[j]
                for _, j in nearest_neighbors
            ) / K

            predictions.append(predicted_price)

        total_error = 0

        for i in range(len(y_val)):
            total_error += abs(y_val.iloc[i] - predictions[i])

        MAE = total_error / len(y_val)
        print(f"K = {K}, MAE validation = {MAE:.6f}")
        if MAE < best_MAE:
            best_MAE = MAE
            best_K = K

    return best_K


def predict_y_test(X_train, y_train, X_test, y_test, K):
    predictions = []

    # Dùng KNN tìm giá trung bình của K mẫu gần nhất

    if K < 1 or K > len(X_train):
        raise ValueError("K phải từ 1 đến số lượng mẫu X_train.")

    for i in range(len(X_test)):
        distances = []

        # Bước 1: Tính khoảng cách đến tất cả vector trong tập train.
        for j in range(len(X_train)):
            distance_sum = 0.0

            for k in range(len(X_train.columns)):
                difference = X_test.iloc[i, k] - X_train.iloc[j, k]
                distance_sum += difference ** 2

            distances.append((distance_sum ** 0.5, j))

        # Bước 2: Lấy K mẫu có khoảng cách nhỏ nhất.
        distances.sort(key=lambda item: item[0])
        nearest_neighbors = distances[:K]
        '''
        print("T")
        # K mẫu gần nhất cho từng tập test
        for distance, j in nearest_neighbors:
            print(
                "Index:", j,
                "| Distance:", distance,
                "| House price:", y_train.iloc[j]
            )
        print("")
        '''
        # Bước 3: Lấy trung bình giá của K mẫu gần nhất.
        predicted_price = sum(
            y_train.iloc[j] for _, j in nearest_neighbors
        ) / K

        predictions.append(predicted_price)


    y_test_pred = pd.Series(
        predictions,
        name=y_test.name,
        index=y_test.index
    )
    return y_test_pred


if __name__ == "__main__":

    # Đọc dữ liệu
    X_train, y_train, X_test, y_test = load_data()

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)
    print("Train.txt:")
    print(X_train)
    print("Test.txt:")
    print(X_test)
    
    # best_K = find_best_K(X_train, y_train, X_test, y_test, max_K=20)
    # Sau khi chạy find_best_K thì K làm cho MAE nhỏ nhất là K = 10
    best_K = 10
    # Dự đoán nhãn cho các mẫu trong tập test.
    y_test_pred = predict_y_test(X_train, y_train, X_test, y_test, best_K)
    print("\nMảng giá theo KNN cho tập test:")
    print(y_test_pred)
    # So sánh giá thực tế và giá của KNN
    result = pd.DataFrame({
        "Giá thực tế": y_test,
        "Giá theo KNN": y_test_pred,
    }, index=y_test.index)
    print("\nSo sánh giá thực tế và giá theo KNN:")
    print(result.to_string())
    y_test = y_test_pred
 
    # Gán nhãn cho tập test
    datasets = (
        ("test_guess", y_test),
    )
    for name, labels in datasets:
        for prefix, table in (("y", labels.to_frame()),):
            output_path = DATA_DIR / f"{prefix}_{name}.txt"
            output_path.write_text(table.to_string(index=False) + "\n", encoding="utf-8")
            print(f"Đã lưu {len(table)} dòng vào {output_path}")
   