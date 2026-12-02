# Real Estate Valuation — Dự đoán giá nhà bằng hồi quy tuyến tính

> Đồ án Machine Learning | Nhóm 5 thành viên | Miniconda · Python · GitHub

## 1. Giới thiệu

Dự án xây dựng mô hình học có giám sát (*Supervised Learning*) để dự đoán **đơn giá nhà** từ sáu đặc trưng của giao dịch bất động sản. Đây là bài toán hồi quy (*Regression*) vì đầu ra là một giá trị số liên tục.

Thuật toán chính là **Linear Regression (hồi quy tuyến tính)**, theo lộ trình 5 tuần của giảng viên. Nhóm tập trung vào phân tích dữ liệu, tiền xử lý, huấn luyện, đánh giá và khả năng tái lập thí nghiệm. Không yêu cầu frontend, backend, cơ sở dữ liệu hay triển khai website.

**Tiến độ tuần 1–2.** Đã gộp hai notebook dự kiến thành [01_data_preparation.ipynb](../notebooks/01_data_preparation.ipynb) và lưu kết quả chạy trên Colab. Phần đọc và hiển thị dữ liệu của tuần 1 đã hoàn thành, còn bước chạy lại trong Miniconda cần xác nhận. Phần tiền xử lý của tuần 2 đã hoàn thành bằng hàm dùng chung trong `src/preprocessing.py`. Xem [báo cáo tiến độ tuần 1](WEEK_1.md).

Đề Word ghi “giá thuê nhà”, còn CSV cung cấp đơn giá giao dịch. Nhóm dùng tên và đơn vị theo nhãn CSV và cần xác nhận phạm vi với giảng viên trước khi trình bày sản phẩm dự đoán giá thuê. Các số liệu thí nghiệm ngày 26/11/2026 là kết quả sơ bộ. Kết quả kiểm thử cuối cùng và các file triển khai chưa được xác nhận hoàn thành.

## 2. Công nghệ và môi trường

| Công cụ | Mục đích |
| --- | --- |
| Miniconda | Tạo môi trường Python theo đề Word; lệnh cài ở báo cáo Day 1 |
| Google Colab (CPU, bổ sung) | Viết và chạy notebook, huấn luyện mô hình miễn phí |
| Python | Ngôn ngữ lập trình |
| Pandas | Đọc, hiển thị, kiểm tra và xử lý dữ liệu |
| NumPy | Tính toán số và ma trận |
| Matplotlib / Seaborn | Trực quan hóa dữ liệu và sai số |
| Scikit-learn | Chia tập, hồi quy tuyến tính, kiểm định chéo và đánh giá |
| Joblib | Lưu và nạp lại mô hình đã huấn luyện |
| Git / GitHub | Quản lý phiên bản, cộng tác và lưu kết quả |

Với 414 mẫu và 6 đặc trưng, CPU là đủ. Không cần GPU, TPU hoặc Anaconda nếu sử dụng Colab. Kaggle Notebook cũng là một lựa chọn thay thế. Thời gian train một mô hình tuyến tính thường rất ngắn; phần cần đầu tư là kiểm tra dữ liệu và thiết kế đánh giá.

## 3. Dataset

- Tệp gốc: `real_estate.csv`.
- Kích thước: **414 mẫu × 8 cột** (gồm số thứ tự, 6 đặc trưng, 1 nhãn).
- Nguồn tham chiếu: [UCI Real Estate Valuation](https://doi.org/10.24432/C5J30W), I-Cheng Yeh. Tên cột và số mẫu khớp với mô tả bộ dữ liệu này theo báo cáo phân tích.
- Phạm vi: giao dịch lịch sử tại Xindian, New Taipei, Đài Loan; mã thời gian từ `2012.667` đến `2013.583`.
- Đầu ra: đơn giá tính theo **10.000 TWD/ping**, với 1 ping xấp xỉ 3,3 m².

| Cột | Ý nghĩa | Đơn vị | Vai trò |
| --- | --- | --- | --- |
| `No` | Số thứ tự giao dịch | Số nguyên | Tra cứu, không dùng để train |
| `X1 transaction date` | Thời điểm giao dịch | Năm thập phân | Feature |
| `X2 house age` | Tuổi nhà | Năm | Feature |
| `X3 distance to the nearest MRT station` | Khoảng cách tới ga MRT gần nhất | Mét | Feature |
| `X4 number of convenience stores` | Số cửa hàng tiện lợi trong khu vực đi bộ được | Số nguyên | Feature |
| `X5 latitude` | Vĩ độ | Độ | Feature / chia nhóm |
| `X6 longitude` | Kinh độ | Độ | Feature / chia nhóm |
| `Y house price of unit area` | Đơn giá nhà | 10.000 TWD/ping | Target / Label |

Ví dụ, `Y = 38.45` tương đương 384.500 TWD/ping. Dataset không có diện tích giao dịch nên không thể suy ra tổng giá căn nhà nếu thiếu thông tin bổ sung.

### 3.1. Kết quả kiểm tra chất lượng ban đầu

Theo báo cáo phân tích dữ liệu:

| Kiểm tra | Kết quả |
| --- | ---: |
| Số mẫu | 414 |
| Giá trị thiếu / vô hạn | 0 |
| ID trùng | 0 |
| Dòng trùng hoàn toàn sau khi bỏ `No` | 0 |
| Giá trị vi phạm miền cơ bản | 0 |
| Nhóm có cùng 6 đặc trưng nhưng giá khác nhau | 20 nhóm (40 dòng) |
| Số cặp tọa độ khác nhau | 259 |
| Mẫu tuổi nhà bằng 0 | 17 |
| Mẫu có 0 cửa hàng tiện lợi | 67 |

### 3.2. Phân bố và độ phủ dữ liệu

| Biến | Nhỏ nhất | Trung vị | Lớn nhất |
| --- | ---: | ---: | ---: |
| Tuổi nhà (năm) | 0 | 16,1 | 43,8 |
| Khoảng cách MRT (m) | 23,38 | 492,23 | 6.488,02 |
| Số cửa hàng | 0 | 4 | 10 |
| Đơn giá | 7,6 | 38,45 | 117,5 |

| Khoảng cách MRT | Số mẫu | Tỷ lệ |
| --- | ---: | ---: |
| Dưới 500 m | 211 | 51,0% |
| 500 m – dưới 1 km | 65 | 15,7% |
| 1 – dưới 2 km | 65 | 15,7% |
| 2 – dưới 4 km | 40 | 9,7% |
| Từ 4 km trở lên | 33 | 8,0% |

Khoảng cách MRT có tương quan Pearson với giá là −0,674 và Spearman là −0,776, lớn nhất về độ lớn trong sáu đầu vào theo báo cáo. Tương quan không chứng minh quan hệ nhân quả và không phải căn cứ duy nhất để bỏ đặc trưng.

### 3.3. Quy tắc chọn và lọc mẫu

**Giữ cả 414 giao dịch hợp lệ cho phiên bản đầu tiên.** Không chỉ chọn những căn nhà gần giống nhau, không ép mỗi loại chỉ có một mẫu và không nhân bản mẫu hiếm để cân bằng một cách máy móc.

- Giữ nhiều mẫu hợp lệ cùng nhóm để mô hình quan sát được biến động giá; duy trì độ phủ nhà mới/cũ, gần/xa MRT và nhiều mức giá.
- Bỏ `No` khỏi ma trận đầu vào nhưng giữ trong dữ liệu gốc để tra cứu.
- Giữ tuổi nhà 0 và số cửa hàng 0 vì đây là các giá trị hợp lệ theo ý nghĩa cột.
- Giữ 40 dòng cùng thông số nhưng khác giá: chưa có mã căn hộ/giao dịch để xác định là bản sao. Ví dụ `No=167` và `No=259` có cùng 6 đặc trưng nhưng giá 73,6 và 63,3.
- Gắn cờ rà soát `No=271` (giá 117,5) và `No=114` (giá 7,6); chưa loại khi chưa xác minh được lỗi.
- Dùng IQR để phát hiện mẫu cần kiểm tra, không tự động xóa outlier. Ngưỡng mô tả khoảng cách MRT 3.201,71 m gắn cờ 37 mẫu, bao gồm cả 33 mẫu từ 4 km trở lên.
- Nếu thử lọc hoặc biến đổi có học tham số, tính các ngưỡng trên phần fit của từng fold; validation/test giữ nguyên. Mọi thay đổi dữ liệu phải được ghi lý do và có thể tái lập.

## 4. Quy trình Machine Learning

```mermaid
flowchart TD
    A[CSV gốc: 414 mẫu] --> B[Kiểm tra chất lượng và xác định X, y]
    B --> C[Chia nhóm theo tọa độ]
    C --> D[Train: 344 mẫu]
    C --> E[Test: 70 mẫu giữ riêng]
    D --> F[GroupKFold 5 folds]
    F --> G[Baseline và Linear Regression]
    G --> H[Chọn phương án bằng Validation]
    H --> I[Fit mô hình cuối trên Train]
    I --> J[Đánh giá Test một lần sau khi chốt]
    E --> J
    I --> K[Lưu pipeline / model joblib]
    J --> L[Metrics, biểu đồ và báo cáo]
```

### 4.1. Bốn tập dữ liệu

Thay vì chia ngẫu nhiên từng dòng bằng `train_test_split`, phương án mặc định của báo cáo là **GroupShuffleSplit theo cặp vĩ độ – kinh độ**, để cùng một tọa độ không xuất hiện ở cả Train và Test.

| Biến | Kích thước dự kiến | Công dụng |
| --- | --- | --- |
| `X_train` | (344, 6) | Đặc trưng dùng để train |
| `y_train` | (344,) | Nhãn tương ứng với X_train |
| `X_test` | (70, 6) | Đặc trưng dùng để kiểm thử |
| `y_test` | (70,) | Nhãn thật dùng để đánh giá |

Train gồm 207 tọa độ, Test gồm 52 tọa độ. `test_size=0.2` áp dụng cho **số nhóm** nên tỷ lệ dòng Test thực tế là 70/414 (16,9%), không phải đúng 20% số dòng. Cách chia chỉ đảm bảo tọa độ không trùng chính xác, không đảm bảo hai vùng địa lý hoàn toàn tách biệt.

```python
from src.preprocessing import prepare_splits

X_train, y_train, X_test, y_test = prepare_splits()
groups_train = X_train.groupby(["X5 latitude", "X6 longitude"]).ngroup()
```

`random_state=42` cố định yếu tố ngẫu nhiên để tái tạo phép chia khi dữ liệu, thứ tự dòng, cấu hình và môi trường tương thích không thay đổi. Không thử nhiều seed để chọn điểm Test đẹp nhất.

**Lưu và hiển thị dữ liệu.** Dự án lưu một CSV nguồn tại `data/real_estate.csv`. Hàm `prepare_splits()` kiểm tra, lọc và chia dữ liệu trong RAM. Mỗi phiên Colab gọi lại hàm để tạo bốn biến. Dùng `display()` trong notebook để xem mẫu và kích thước của từng biến.

```python
from IPython.display import display

for name, part in {
    "X_train": X_train, "y_train": y_train,
    "X_test": X_test, "y_test": y_test
}.items():
    print(name, part.shape)
    display(part.head(10))
```

Có thể dùng `pd.concat([X_train, y_train], axis=1)` để kiểm tra sự tương ứng giữa thông số và giá. Việc hiển thị Test phục vụ minh chứng cho giảng viên. Nhóm chọn cách xử lý và mô hình dựa trên các lượt kiểm định trong Train.

**Phương án thay thế:** nếu mục tiêu là dự đoán giao dịch tương lai, báo cáo đề xuất chia theo thời gian `X1 >= 2013.500` cho Test (344/70, có 27 tọa độ chung). Đây là câu hỏi đánh giá khác; không đổi phương án dựa trên kết quả Test.

### 4.2. Huấn luyện và lưu mô hình

Linear Regression học hệ số `w1...w6` và hệ số chặn `b` sao cho dự đoán `y_hat = b + w1*x1 + ... + w6*x6` phù hợp với dữ liệu huấn luyện theo tiêu chí bình phương sai số.

- Baseline: dự đoán trung vị của nhãn phần fit.
- Thuật toán chính: Linear Regression với cả 6 feature ban đầu.
- Cải tiến đề xuất: thử `log1p` cho khoảng cách MRT, chuẩn hóa hoặc lựa chọn đặc trưng nếu phù hợp; so sánh bằng GroupKFold trên Train. Chuẩn hóa không mặc nhiên cải thiện hồi quy tuyến tính OLS.
- Random Forest là thí nghiệm tham khảo hoặc mở rộng, không thay thế yêu cầu hồi quy tuyến tính của giảng viên.
- Nếu giảng viên yêu cầu tự cài đặt thuật toán từ công thức, dùng NumPy (ví dụ `np.linalg.lstsq`) và đối chiếu với scikit-learn. Cần xác nhận yêu cầu này trước.

Ví dụ baseline và Linear Regression sử dụng cùng các fold. Mỗi mẫu Train được dự đoán khi nằm trong fold validation; Test không tham gia lựa chọn.

```python
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

cv = GroupKFold(n_splits=5)
candidates = {
    "Median baseline": DummyRegressor(strategy="median"),
    "Linear Regression": LinearRegression(),
}

for name, estimator in candidates.items():
    pred = cross_val_predict(estimator, X_train, y_train,
                             cv=cv, groups=groups_train)
    print(name, {
        "MAE": mean_absolute_error(y_train, pred),
        "RMSE": np.sqrt(mean_squared_error(y_train, pred)),
        "R2": r2_score(y_train, pred),
    })
```

Sau khi chốt phương án bằng validation, ví dụ dưới đây minh họa fit và lưu mô hình tuyến tính cơ bản (nếu có tiền xử lý, lưu toàn bộ `Pipeline` thay vì chỉ estimator):

```python
from pathlib import Path
import joblib

model = LinearRegression()
model.fit(X_train, y_train)
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/linear_regression.joblib")
```

`fit()` là huấn luyện; `predict()` là dùng mô hình đã học; `joblib.dump()` là lưu trạng thái mô hình xuống file nhị phân. File `.joblib` không nhất thiết chứa 4 tập dữ liệu và không tự chạy độc lập. Các thành viên có thể dùng chung model chính thức mà không cần train lại. Chỉ `joblib.load()` file từ nguồn đáng tin cậy và dùng phiên bản thư viện tương thích.

### 4.3. Đánh giá cuối cùng (tuần 5)

Chỉ chạy phần này sau khi chốt mô hình và tiền xử lý bằng validation trên Train:

```python
model = joblib.load("models/linear_regression.joblib")
y_pred = model.predict(X_test)

metrics = {
    "MAE": mean_absolute_error(y_test, y_pred),
    "MSE": mean_squared_error(y_test, y_pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
    "R2": r2_score(y_test, y_pred),
    "MAPE_percent": np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
    "within_10_percent": np.mean(np.abs((y_test - y_pred) / y_test) <= 0.1) * 100,
}
print(metrics)
```

Ví dụ này dùng MAPE vì nhãn của dataset đều dương. Nếu dữ liệu khác có nhãn bằng 0 hoặc gần 0, cần xem lại tính phù hợp của chỉ số phần trăm.

| Chỉ số | Ý nghĩa | Mục tiêu |
| --- | --- | --- |
| MAE | Sai số tuyệt đối trung bình, cùng đơn vị đơn giá | Thấp |
| MSE | Sai số bình phương trung bình, đơn vị bình phương | Thấp |
| RMSE | Căn bậc hai của MSE, nhạy với sai số lớn, cùng đơn vị đơn giá | Thấp |
| R² | Mức cải thiện sai số bình phương so với dự đoán giá trung bình; có thể âm | Cao, tối đa 1 |
| MAPE | Sai số phần trăm tuyệt đối trung bình | Thấp |
| Within ±10% | Tỷ lệ mẫu có sai số tương đối không vượt quá 10% | Cao |

R² = 0,89 không có nghĩa là 89% căn nhà được dự đoán đúng. Không gọi `100% - MAPE` là Accuracy tiêu chuẩn. Nếu báo cáo tỷ lệ dự đoán trong ngưỡng, ghi rõ ngưỡng và số mẫu. Không cam kết R² 0,89 hay 0,96 trước khi đánh giá.

## 5. Kết quả nghiên cứu sơ bộ

Bảng dưới trích từ báo cáo phân tích ngày 26/11/2026. Đây là dự đoán validation ghép từ **5-fold GroupKFold trên 344 mẫu Train**, không phải kết quả Test 70 mẫu. MAE/RMSE tính theo đơn vị 10.000 TWD/ping. Random Forest dùng 300 cây, `min_samples_leaf=3`, `random_state=42`.

| Mô hình / cách lọc phần fit | MAE | RMSE | MAE nhóm từ 4 km (24 mẫu) |
| --- | ---: | ---: | ---: |
| Median baseline, giữ tất cả | 10,60 | 13,58 | 22,11 |
| Linear Regression, giữ tất cả | 6,72 | 9,48 | 5,58 |
| Random Forest, giữ tất cả | 5,59 | 8,46 | 3,69 |
| Random Forest, lọc giá IQR | 5,46 | 8,26 | 3,65 |
| Random Forest, lọc khoảng cách IQR | 5,79 | 8,63 | 6,50 |
| Random Forest, lọc cả hai | 5,71 | 8,48 | 6,70 |

Lọc giá chỉ giảm MAE 0,13 trong lần thử Random Forest, trong khi lọc khoảng cách làm MAE nhóm xa MRT tăng từ 3,69 lên 6,50. Vì vậy, đề xuất giữ mẫu hợp lệ làm mặc định; không coi thí nghiệm nhỏ này là bằng chứng tổng quát rằng một mô hình luôn tốt hơn mô hình khác.

### Kết quả Test của bản v1

Hồi quy tuyến tính v1 đạt MAE **6,05**, RMSE **8,37** (10.000 TWD/ping) và R² **0,666** trên 70 giao dịch Test. Xem [báo cáo tiến độ tuần 3](week3_v1.md) và [notebook hồi quy tuyến tính](../notebooks/02_linear_regression.ipynb). Nhóm sẽ chọn cấu hình cuối bằng validation trên Train.

### Kết quả Test của mô hình cuối — chờ chốt cấu hình

| Mô hình đã chốt | MAE | RMSE | R² | MAPE | Within ±10% |
| --- | --- | --- | --- | --- | --- |
| Linear Regression / phương án được chọn | Chờ đánh giá | Chờ đánh giá | Chờ đánh giá | Chờ đánh giá | Chờ đánh giá |

Báo cáo cuối cần kèm biểu đồ giá thực tế so với dự đoán, phân bố phần dư (`y_test - y_pred`) và MAE theo nhóm khoảng cách cùng số lượng mẫu. Nhóm từ 4 km có 9 mẫu Test nên cần thận trọng khi diễn giải.

## 6. Cấu trúc repository dự kiến

```text
house-price-prediction/
├── data/
│   └── real_estate.csv
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_linear_regression.ipynb
│   ├── 03_optimization.ipynb
│   └── 04_evaluation.ipynb
├── src/                                # Hàm dùng chung, nếu cần tách khỏi notebook
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   └── linear_regression.joblib
├── results/
│   ├── metrics.json
│   ├── predictions.csv
│   └── figures/
│       ├── correlation.png
│       ├── actual_vs_predicted.png
│       └── residuals.png
├── reports/
│   ├── bao_cao_real_estate.md
│   └── final_report.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

Đây là khung đích, không phải danh sách file đã có. Notebook là sản phẩm chính; chỉ tách `src/` khi có hàm cần tái sử dụng. Các notebook chạy độc lập nên nạp lại dữ liệu và gọi cùng hàm chia tập; biến Python không tự chuyển giữa các phiên Colab.

## 7. Phân công nhóm 5 thành viên

| Thành viên | Vai trò | Trách nhiệm | Sản phẩm bàn giao |
| --- | --- | --- | --- |
| 1 | Data Engineer | Chuẩn bị môi trường, giữ CSV gốc, kiểm tra schema, giá trị thiếu, trùng lặp, gắn cờ mẫu bất thường | Phần môi trường và dữ liệu gốc trong `01_data_preparation.ipynb`, nhật ký kiểm tra |
| 2 | Data Analysis & Preprocessing | EDA, phân tích tương quan và độ phủ, thống nhất chia theo tọa độ, xây hàm tiền xử lý và hiển thị 4 tập | Phần tiền xử lý và phân tích Train trong `01_data_preparation.ipynb`, `preprocessing.py` |
| 3 | Linear Regression | Nghiên cứu công thức, cài đặt thuật toán chính, train baseline và mô hình tuyến tính, lưu model | `02_linear_regression.ipynb`, `train.py`, model |
| 4 | Model Validation & Optimization | Thiết kế GroupKFold, so sánh biến đổi/đặc trưng, phân tích overfitting, chọn phương án trên Train, hỗ trợ người 3 | `03_optimization.ipynb`, bảng kết quả validation |
| 5 | Evaluation & Integration | Viết hàm metrics, kiểm thử Test sau khi chốt, vẽ biểu đồ sai số, kiểm tra tái lập, tổng hợp báo cáo | `04_evaluation.ipynb`, `evaluate.py`, `results/`, báo cáo |

Mỗi thành viên đều có nhiệm vụ lập trình và giải thích kết quả. Người 3 và 4 có thể nghiên cứu thuật toán trước khi dữ liệu được bàn giao; người 5 chuẩn bị hàm đánh giá và kiểm thử từ tuần 1, không cần đợi đến tuần 5. Cả nhóm tham gia viết phần báo cáo thuộc công việc của mình.

**Quy ước bàn giao:** người 1 xác nhận dữ liệu đầu vào → người 2 bàn giao quy tắc chia và schema → người 3, 4 phối hợp thử nghiệm trên Train → người 5 đánh giá sau khi chốt cấu hình. Trưởng nhóm kỹ thuật (nhóm tự chọn) duyệt thay đổi liên quan đến dữ liệu, phép chia và phiên bản model.

## 8. Lộ trình thực hiện 5 tuần

Lộ trình bám các yêu cầu trong đề Word. Nhóm đề xuất phần phân công và tiêu chí bàn giao chi tiết. [Đề đồ án](NMCNTT-HousePrediction.docx)

| Tuần | Yêu cầu chính | Phân công | Tiêu chí hoàn thành |
| --- | --- | --- | --- |
| 1 | Cài môi trường, thư viện; chuẩn bị, load và show dữ liệu | 1: môi trường và CSV; 2: kiểm tra schema; 3: tìm hiểu hồi quy; 4: nghiên cứu validation; 5: tạo repo/checklist đánh giá | Chạy notebook chuẩn bị dữ liệu trong môi trường Miniconda, ghi phiên bản thư viện, hiển thị CSV và hai cặp X/y |
| 2 | Tiền xử lý dữ liệu | 1: kiểm tra chất lượng; 2: EDA và chia X/y; 3: chuẩn bị code baseline; 4: thiết kế CV; 5: viết kiểm tra tính toàn vẹn | 4 biến đúng kích thước, không trùng nhóm tọa độ, ghi lại quy tắc giữ/lọc mẫu |
| 3 | Cài đặt hồi quy tuyến tính | 3: thuật toán và train; 4: CV; 1–2: xác nhận dữ liệu; 5: kiểm tra hàm metrics | Mô hình Linear Regression đầu tiên, kết quả validation và model có thể lưu/nạp |
| 4 | Tiếp tục hồi quy tuyến tính | 3–4: thử biến đổi, chọn đặc trưng; 1–2: kiểm tra tác động lọc; 5: chuẩn bị biểu đồ/báo cáo | So sánh các phương án trên cùng CV, chốt model mà không dùng điểm Test |
| 5 | Chạy trên tập kiểm thử và báo cáo | 5: đánh giá/tích hợp; 3–4: chốt và bàn giao model; 1–2: hoàn thiện tài liệu dữ liệu; cả nhóm: rà soát báo cáo | Test metrics, biểu đồ, file model, README, báo cáo cuối, ứng dụng dự đoán đơn giản, hướng dẫn sử dụng và video demo |

Notebook chung có mục 1–2 cho tuần 1 và mục 3–4 cho tuần 2. Phần tuần 2 đã kiểm tra chất lượng dữ liệu, ghi quy tắc giữ và lọc mẫu, tách sáu đặc trưng với nhãn đơn giá, rồi chia theo tọa độ. Kết quả giữ đủ 414 giao dịch với **344 Train, 70 Test và 0 tọa độ chung**. Notebook hiển thị hai cặp X/y và phân tích phân bố cùng tương quan trên Train. Mỗi tuần vẫn nộp báo cáo tiến độ theo phân công.

## 9. Hướng dẫn chạy trên Google Colab

1. Truy cập [Google Colab](https://colab.research.google.com/), tạo notebook hoặc mở file `.ipynb` từ GitHub.
2. Chọn **Runtime → Change runtime type → Hardware accelerator: None/CPU**.
3. Đưa dự án vào Colab và giữ cấu trúc `src/preprocessing.py`, `data/real_estate.csv` và `notebooks/`. Chuyển thư mục hiện tại đến thư mục gốc của dự án.
4. Mở `01_data_preparation.ipynb` và chạy tất cả các ô để kiểm tra môi trường, đọc CSV, chia tập và xem kết quả.
5. Khi các notebook huấn luyện, tối ưu và đánh giá đã có, chạy chúng theo thứ tự 03–05 và dùng cùng cấu hình chia dữ liệu. Chỉ chạy đánh giá cuối khi đã chốt mô hình.
6. Lưu notebook kèm output, tải các file model/metrics cần nộp về máy hoặc Google Drive và commit lên GitHub nếu được phép chia sẻ.

### 9.1. Kiểm tra môi trường (tuần 1)

```python
import sys
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import joblib

print("Python:", sys.version)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Joblib:", joblib.__version__)
```

Nếu thiếu thư viện, có thể cài bằng `%pip install pandas numpy scikit-learn matplotlib seaborn joblib`. Báo cáo sơ bộ sử dụng pandas 2.2.3 và scikit-learn 1.8.0. Nhóm cần ghi lại phiên bản thực tế của toàn bộ môi trường vào `requirements.txt` sau khi kiểm chứng, thay vì giả định Colab luôn giữ nguyên các phiên bản.

### 9.2. Load và show dataset

```python
from IPython.display import display

df = pd.read_csv("data/real_estate.csv")  # Chạy từ thư mục dự án
print("Số mẫu, số cột:", df.shape)
display(df.head(10))
df.info()
display(df.describe())
print("Giá trị thiếu:\n", df.isna().sum())
print("Số dòng trùng bỏ No:", df.drop(columns=["No"]).duplicated().sum())
```

Kết quả dự kiến với dữ liệu gốc trong báo cáo: `(414, 8)`. Sau khi chạy, lưu notebook cùng output để giảng viên có thể kiểm tra mà không phải khởi động lại phiên Colab. Các file upload tạm và biến RAM có thể mất khi phiên kết thúc; GitHub không tự động đồng bộ các file này.

## 10. Quy tắc làm việc chung trên GitHub

- Một repository chung; branch `main` giữ bản ổn định. Mỗi người làm branch riêng, mở Pull Request và review trước khi merge.
- Thống nhất dữ liệu gốc, thứ tự dòng, cách chia nhóm, `random_state=42`, tên feature, đơn vị nhãn và phiên bản thư viện.
- Không sửa trực tiếp dữ liệu gốc; ghi thay đổi vào nhật ký xử lý. Không dùng Test để chọn biến đổi, đặc trưng, seed hay thuật toán.
- Fit các bước có học tham số (imputer, scaler, chọn feature) trong từng fold Train; áp dụng biến đổi cho validation/test tương ứng. Ưu tiên `Pipeline` để tránh data leakage.
- Mỗi người phụ trách notebook khác nhau để giảm xung đột khi merge `.ipynb`. Không commit mật khẩu, token, môi trường ảo hoặc dữ liệu không được phép chia sẻ.
- Mỗi lần thử nghiệm ghi rõ phiên bản dữ liệu, model, tham số, phương pháp chia và kết quả validation. Cả nhóm dùng cùng model chính thức sau khi được chốt.

Ví dụ workflow Git trên máy cá nhân sau khi repository được tạo (thay URL và tên branch thực tế):

```bash
git clone <repository-url>
cd house-price-prediction
git switch -c feature/preprocessing
# Chỉnh sửa các file thuộc nhiệm vụ
git add notebooks/01_data_preparation.ipynb src/preprocessing.py
git commit -m "Add data preprocessing notebook"
git push -u origin feature/preprocessing
```

Sau đó tạo Pull Request trên GitHub. Với Colab có thể lưu bản sao notebook lên GitHub hoặc tải `.ipynb` xuống rồi commit bằng Git.

## 11. Checklist nộp bài

- [ ] Môi trường Miniconda chạy thành công notebook chuẩn bị dữ liệu.
- [x] Đọc, hiển thị và mô tả được dataset 414 mẫu.
- [x] Kiểm tra dữ liệu, giải thích mẫu bất thường và lý do giữ/lọc.
- [x] Tạo và hiển thị `X_train`, `y_train`, `X_test`, `y_test` đúng kích thước và xác nhận hai tập có 0 tọa độ chung.
- [ ] Huấn luyện hồi quy tuyến tính; so sánh baseline và các phương án trên GroupKFold.
- [ ] Lưu/nạp lại model `.joblib` và kiểm tra dự đoán nhất quán.
- [ ] Đánh giá trên Test đã giữ riêng; lưu metrics, dự đoán, biểu đồ và phân tích sai số.
- [ ] Kiểm tra notebook có thể chạy lại từ đầu trên môi trường khác.
- [ ] Hoàn thiện báo cáo cuối, README và phân công đóng góp.

## 12. Giới hạn và tài liệu tham khảo

Dataset nhỏ, chỉ bao phủ một khu vực và một giai đoạn lịch sử. Có các giao dịch cùng thông số nhưng khác giá do có thể thiếu đặc điểm quan trọng (tầng, diện tích, tình trạng nhà). Test theo tọa độ không đánh giá cả khu phố mới; giá cao nhất 117,5 nằm trong Train, còn Test cao nhất 78,3. Do đó không khẳng định mô hình định giá được nhà ở Việt Nam, thị trường hiện tại hay các mức giá ngoài phạm vi dữ liệu.

- Báo cáo nhóm: *Báo cáo phân tích dữ liệu và đề xuất lọc cho mô hình dự đoán giá nhà*, 26/11/2026 (`bao_cao_real_estate.md`, dự kiến lưu trong `reports/`).
- I-Cheng Yeh, [Real Estate Valuation, UCI Machine Learning Repository](https://doi.org/10.24432/C5J30W).
- [Google Colab](https://colab.research.google.com/).
- [Scikit-learn — Linear models](https://scikit-learn.org/stable/modules/linear_model.html).
- [Scikit-learn — GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html).
- [Scikit-learn — GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html).

---

**Mục tiêu cuối cùng:** một dự án Machine Learning có thể tái lập, đúng yêu cầu hồi quy tuyến tính, có bốn tập dữ liệu rõ ràng, mô hình đã huấn luyện, kết quả kiểm thử đáng tin cậy và báo cáo giải thích được các quyết định của nhóm.
