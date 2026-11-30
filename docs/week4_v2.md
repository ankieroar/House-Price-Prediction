# Báo cáo tiến độ tuần 4 — Cải tiến hồi quy tuyến tính v2

## Công việc đã hoàn thành

- Dùng lại quy trình tiền xử lý và chia dữ liệu từ [`src/preprocessing.py`](../src/preprocessing.py) để giữ nguyên tập Train (344 giao dịch thuộc 207 nhóm tọa độ) và tập Test (70 giao dịch thuộc 52 nhóm tọa độ) như phiên bản v1.
- Đánh giá các phương án cải tiến hồi quy tuyến tính bằng `GroupKFold` 5 fold trên tập Train:
  - **Phương án v2.1 (`Linear + log1p(MRT)`):** Biến đổi `log1p` ($\ln(1 + x)$) cho đặc trưng khoảng cách tới ga MRT (`X3`) để giảm độ lệch phải và tuyến tính hóa quan hệ giữa khoảng cách tới ga tàu với đơn giá nhà.
  - **Phương án v2.2 (`Linear + log1p(MRT) + StandardScaler`):** Kết hợp biến đổi `log1p(MRT)` và chuẩn hóa các đặc trưng về trung bình 0, độ lệch chuẩn 1.
  - **Phương án v2.3 (`Linear + log1p(MRT) + Poly(deg=2) + Ridge`):** Kết hợp `log1p(MRT)`, mở rộng đa thức và tương tác bậc 2 (`PolynomialFeatures(degree=2)`), chuẩn hóa `StandardScaler` và hồi quy tuyến tính điều chuẩn $L_2$ (`Ridge(alpha=10.0)`).
- Chọn cấu hình có sai số validation thấp nhất (v2.3), huấn luyện trên toàn bộ 344 giao dịch Train và lưu thành [`models/linear_regression_v2.joblib`](../models/linear_regression_v2.joblib).
- Nạp lại mô hình v2 để dự đoán trên 70 giao dịch của tập Test và lập bảng đối chiếu độ lệch từng giao dịch với mô hình v1.
- Lưu toàn bộ mã nguồn, biểu đồ và bảng kết quả chạy trên Colab trong [notebook cải tiến mô hình](../notebooks/03_optimization.ipynb).

## Kết quả

| Phương pháp | Tập đánh giá | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Dự đoán trung vị | Validation 5 fold | 10,60 | 13,58 | −0,036 |
| Hồi quy tuyến tính v1 | Validation 5 fold | 6,72 | 9,48 | 0,495 |
| Hồi quy tuyến tính v2.1 (`log1p` MRT) | Validation 5 fold | 5,55 | 8,44 | 0,600 |
| Hồi quy tuyến tính v2.2 (`log1p` MRT + `StandardScaler`) | Validation 5 fold | 5,55 | 8,44 | 0,600 |
| Hồi quy tuyến tính v2.3 (`log1p` MRT + Đa thức bậc 2 + `Ridge`) | Validation 5 fold | **5,46** | **8,33** | **0,610** |
| Hồi quy tuyến tính v1 | Test (70 giao dịch) | 6,05 | 8,37 | 0,666 |
| Hồi quy tuyến tính v2.1 (`log1p` MRT) | Test (70 giao dịch) | 5,13 | 7,63 | 0,722 |
| Hồi quy tuyến tính v2.3 (`log1p` MRT + Đa thức bậc 2 + `Ridge`) | Test (70 giao dịch) | **5,03** | **7,41** | **0,738** |

MAE và RMSE tính theo đơn vị 10.000 TWD/ping:

- Trên cùng 5 fold validation của tập Train, biến đổi `log1p` cho khoảng cách tới ga MRT (v2.1) giúp giảm MAE từ **6,72 xuống 5,55** (giảm 17,4% sai số so với v1) và tăng $R^2$ từ **0,495 lên 0,600**.
- Khi kết hợp thêm đặc trưng đa thức bậc 2 và điều chuẩn `Ridge` (v2.3), sai số validation tiếp tục giảm xuống **MAE = 5,46** và **RMSE = 8,33** ($R^2$ đạt **0,610**).
- Trên 70 giao dịch của tập Test, mô hình v2.3 đạt **MAE = 5,03**, **RMSE = 7,41** và **$R^2$ = 0,738** (giảm MAE 1,02 đơn vị, tương đương giảm sai lệch tuyệt đối trung bình khoảng 10.200 TWD/ping hay 16,8% so với v1).

## Việc tiếp theo

- Phân tích phần dư (`y_test - y_pred`) và đánh giá chi tiết các giao dịch có sai số lớn trên tập Test.
- Tổng hợp kết quả so sánh giữa Baseline, v1 và v2 vào báo cáo cuối cùng của đồ án ở tuần 5.
