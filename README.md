# Dự đoán Đơn giá Nhà bằng K-Nearest Neighbors (KNN) — Nhóm B7

Đồ án môn **Nhập môn Công nghệ Thông tin (HCMUS)** — Đề tài 3: Dự đoán đơn giá nhà trên một đơn vị diện tích (`Y house price of unit area`, đơn vị `10.000 TWD/ping`) dựa trên bộ dữ liệu **UCI Real Estate Valuation** (414 giao dịch, 6 đặc trưng `X1–X6`).

Dự án bao gồm đầy đủ pipeline tiền xử lý, chia tập theo nhóm tọa độ `(X5, X6)`, hai phiên bản mô hình KNN (**Tuần 4 — `RMSE_Optimized`** và **Tuần 5 — `KNN_Final`** sử dụng 5-fold `GroupKFold` không data leakage), đóng gói model `.joblib` và **ứng dụng Web cục bộ** (`http://127.0.0.1:8000`) để chạy pipeline và dự đoán so sánh trực quan 2 mô hình.

---

## 1. Kết quả thực nghiệm chính

| Phiên bản | Cấu hình | 5-fold CV RMSE `[0, 1]` | Test RMSE `[0, 1]` | Test RMSE (gốc) | Test MAE (gốc) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Tuần 4 — `RMSE_Optimized`** | MinMax toàn tập, `L2`, `uniform`, `mean`, `K = 11` | — | `0,0719` | `7,9018` | `5,5170` |
| **Tuần 5 — `v0 (Baseline sạch)`** | 5-fold `GroupKFold`, MinMax trong fold, `L2`, `uniform`, `mean`, `K = 6` | `0,0864` | `0,0773` | `8,4943` | `5,9686` |
| **Tuần 5 — `v1 (Tối ưu mức dễ)`** | 5-fold `GroupKFold`, MinMax trong fold, `L1`, `inv_dist`, `median`, `K = 25` | `0,0807` | `0,0717` | `7,8746` | `5,4971` |
| **Tuần 5 — `v2 (KNN Final)` ★** | **5-fold `GroupKFold`, `log1p(X3)`, `RobustScaler`, `L1`, `inv_dist`, `median`, `K = 20`** | **`0,0756`** | **`0,0672`** | **`7,3902`** | **`4,7557`** |

*(Đơn vị gốc: `10.000 TWD/ping`; tập Train gồm 344 giao dịch / 207 nhóm tọa độ, tập Test gồm 70 giao dịch / 52 nhóm tọa độ, **0 tọa độ trùng**.)*

---

## 2. Cấu trúc dự án

```text
house_price_prediction/
├── app/                              # Ứng dụng Web cục bộ (Python http.server thuần)
│   ├── server.py                     # Điểm khởi chạy server tại http://127.0.0.1:8000
│   ├── config.py                     # Cấu hình đường dẫn, host/port, đặc trưng
│   ├── routes.py                     # Định tuyến REST API & tệp tĩnh
│   ├── pipeline_service.py           # Chạy chuẩn hóa & huấn luyện lại 2 mô hình từ web
│   ├── predict_service.py            # Nạp .joblib, dự đoán song song & tính sai số
│   └── static/                       # Giao diện Frontend (HTML/CSS/JS)
├── data/
│   ├── real_estate.csv               # Dữ liệu gốc (414 giao dịch, 8 cột)
│   ├── real_estate_normalized.csv    # Dữ liệu chuẩn hóa Min-Max [0, 1] (sinh bởi normalize_data.py)
│   ├── X_train.txt, y_train.txt      # Tập Train (344 mẫu)
│   ├── X_test.txt, y_test.txt        # Tập Test (70 mẫu)
│   └── y_test_predict_final.txt      # Dự đoán của KNN Final trên 70 mẫu Test
├── models/                           # Tự sinh khi chạy bước 3 & 4 (hoặc tải từ GitHub Releases)
│   ├── knn_final.joblib              # Model KNN Final (Tuần 5, v2, K=20)
│   └── knn_rmse_optimized.joblib     # Model RMSE Optimized (Tuần 4, K=11)
├── notebooks/
│   ├── 01_data_preparation.ipynb     # Notebook tiền xử lý & chia tập
│   └── 04_knn.ipynb                  # Notebook thực nghiệm KNN
├── src/
│   ├── normalize_data.py             # Chuẩn hóa Min-Max về [0, 1]
│   ├── preprocessing.py              # Làm sạch & chia Train/Test theo nhóm tọa độ
│   ├── RMSE_Optimized.py             # KNN Tuần 4 tối ưu tốc độ (Broadcasting + np.cumsum)
│   └── KNN_Final.py                  # KNN Tuần 5 tối ưu chất lượng (5-fold GroupKFold, v0→v2)
├── requirements.txt                  # Danh sách thư viện Python cần thiết
├── Bao_Cao_Tong_Ket_Final.docx       # Báo cáo tổng kết đồ án chính thức
└── README.md                         # Hướng dẫn cài đặt & kiểm thử sản phẩm
```

---

## 3. Yêu cầu hệ thống & Cài đặt môi trường

### Yêu cầu
- **Python `>= 3.10`** (khuyến nghị **Python 3.12**, đã kiểm thử trên Windows và Linux/macOS).
- Các thư viện Python (khai báo sẵn trong [`requirements.txt`](requirements.txt)):
  - **Bắt buộc để chạy pipeline & Web App:** `numpy`, `pandas`, `scikit-learn`, `joblib`
  - **Tùy chọn (nếu mở Jupyter Notebook):** `matplotlib`, `ipykernel`
- Ứng dụng Web cục bộ sử dụng thư viện chuẩn `http.server` của Python, **không cần cài thêm Flask/FastAPI hay Node.js**.

### Cách 1: Cài đặt nhanh bằng `venv` (khuyến nghị)

Mở terminal tại thư mục gốc `house_price_prediction/`:

**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Trên macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Cách 2: Cài đặt bằng Miniconda / Conda

```bash
conda create -n realestate python=3.12 -y
conda activate realestate
pip install -r requirements.txt
```

---

## 4. Hướng dẫn chạy & kiểm thử Pipeline bằng dòng lệnh (CLI)

Đảm bảo bạn đang đứng tại thư mục gốc dự án và đã kích hoạt môi trường ảo (`.venv` hoặc `realestate`), sau đó chạy tuần tự 4 bước sau:

### Bước 1: Chuẩn hóa dữ liệu Min-Max (`[0, 1]`)
```bash
python src/normalize_data.py
```
- **Kết quả kỳ vọng:** In bảng `min/max` của `X1–X6`, `Y` và tạo/cập nhật `data/real_estate_normalized.csv` (`414` dòng, `8` cột).

### Bước 2: Làm sạch & chia tập Train/Test theo nhóm tọa độ `(X5, X6)`
```bash
python src/preprocessing.py --source normalized
```
- **Kết quả kỳ vọng:**
  - `Số dòng không hợp lệ: 0`, `Số dòng trùng bị bỏ: 0`, `Số dòng giữ lại: 414`.
  - Xuất 4 tệp trong `data/`: `X_train.txt` (`344` dòng), `y_train.txt` (`344` dòng), `X_test.txt` (`70` dòng), `y_test.txt` (`70` dòng), **0 tọa độ trùng** giữa Train và Test.

### Bước 3: Huấn luyện & đánh giá mô hình Tuần 4 (`RMSE_Optimized.py`)
```bash
python src/RMSE_Optimized.py
```
- **Kết quả kỳ vọng:**
  - In bảng RMSE cho `K = 1..20` trên tập Test (thang `[0, 1]`).
  - Tìm ra `K = 11` với `RMSE = 0.0719`.
  - Tự động lưu model vào `models/knn_rmse_optimized.joblib`.

### Bước 4: Huấn luyện & đánh giá mô hình Tuần 5 (`KNN_Final.py`)
```bash
python src/KNN_Final.py
```
- **Kết quả kỳ vọng:**
  - Chạy đánh giá sạch **5-fold `GroupKFold`** qua 3 giai đoạn `v0 → v1 → v2`.
  - In bảng kết quả với `v2 (log1p(X3) + Scaler)` đạt:
    - `CV_RMSE_[0,1] = 0.0756`
    - `Test_RMSE_[0,1] = 0.0672`
    - `Test_RMSE = 7.3902` (`10.000 TWD/ping`)
    - `Test_MAE = 4.7557` (`10.000 TWD/ping`)
  - Tự động lưu dự đoán vào `data/y_test_predict_final.txt` và lưu model vào `models/knn_final.joblib`.

---

## 5. Hướng dẫn chạy & kiểm thử Ứng dụng Web cục bộ

### Khởi chạy server
```bash
python app/server.py
```
Khi terminal hiện:
```text
Đang chạy ứng dụng tại: http://127.0.0.1:8000
Nhấn Ctrl + C để dừng máy chủ.
```
Mở trình duyệt và truy cập **`http://127.0.0.1:8000`**.

### Kịch bản kiểm thử nhanh trên giao diện Web
1. **Kiểm tra trạng thái hệ thống:** Xác nhận trạng thái file dữ liệu chuẩn hóa và 2 file model (`knn_final.joblib`, `knn_rmse_optimized.joblib`) đã sẵn sàng.
2. **Chạy pipeline trực tiếp từ Web (tùy chọn):** Thử bấm các nút *Chuẩn hóa dữ liệu*, *Huấn luyện KNN Final*, *Huấn luyện RMSE Optimized* để xác nhận server chạy lại script và cập nhật kết quả/log thành công.
3. **Dự đoán & đối chiếu song song 2 mô hình:**
   - Bấm nút **Điền mẫu ngẫu nhiên từ tập Test** (hoặc tự nhập 6 đặc trưng `X1–X6` và *Giá thực tế* tùy chọn).
   - Bấm **Dự đoán** → hệ thống trả về đơn giá dự đoán (`10.000 TWD/ping`) của cả **KNN Final (Tuần 5)** và **RMSE Optimized (Tuần 4)**, kèm sai số tuyệt đối, sai số `%` và tỉ lệ chính xác so với giá thực tế.

### Danh sách REST API nội bộ (nếu kiểm thử bằng `curl` / script)
- `GET /api/status` — Trạng thái dữ liệu & 2 file model `.joblib`.
- `GET /api/sample` — Lấy ngẫu nhiên 1 mẫu từ tập Test gốc.
- `POST /api/normalize` — Chạy `normalize_data.py` và `preprocessing.py --source normalized`.
- `POST /api/train/knn-final` — Chạy lại `src/KNN_Final.py`.
- `POST /api/train/rmse-optimized` — Chạy lại `src/RMSE_Optimized.py`.
- `POST /api/predict` — Dự đoán từ JSON `{x1, x2, x3, x4, x5, x6, actual_price?}`.

---

## 6. Xử lý nhanh một số lỗi thường gặp

- **Lỗi `PermissionError` khi chạy `normalize_data.py`:** Đóng file `data/real_estate_normalized.csv` nếu đang mở trong Excel rồi chạy lại.
- **Lỗi `Address already in use` trên cổng `8000`:** Tắt tiến trình Python cũ đang chạy `app/server.py` hoặc đổi giá trị `PORT` trong `app/config.py`.
- **Web báo chưa có file `.joblib`:** Chạy lại Bước 3 (`python src/RMSE_Optimized.py`) và Bước 4 (`python src/KNN_Final.py`), hoặc bấm nút huấn luyện trực tiếp trên giao diện Web.
- **Lỗi font/encoding tiếng Việt trên Windows PowerShell cũ:** Chạy `chcp 65001` hoặc dùng `python -X utf8 ...`.

---

## 7. Thông tin nhóm thực hiện (Nhóm B7)

| STT | Họ và tên | MSSV | Vai trò |
| :---: | :--- | :---: | :---: |
| 1 | Đặng Trần Anh Kiệt | 26120200 | Nhóm trưởng |
| 2 | Làu Ngọc Bảo | 26120495 | Thành viên |
| 3 | Nguyễn Công Khải | 26120154 | Thành viên |
| 4 | Đặng Thái Kim | 26120208 | Thành viên |
| 5 | Nguyễn Hoàng Gia Bảo | 26120028 | Thành viên |
