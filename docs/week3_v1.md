# Báo cáo tiến độ tuần 3 — Hồi quy tuyến tính v1

## Công việc đã hoàn thành

- Viết [`src/train.py`](../src/train.py) để dùng lại quy trình tiền xử lý và chia dữ liệu. Tập Train có 344 giao dịch thuộc 207 nhóm tọa độ. Tập Test có 70 giao dịch được giữ riêng để đánh giá.
- Dùng GroupKFold với 5 fold trên Train để so sánh hồi quy tuyến tính dùng đủ sáu đặc trưng với phương án dự đoán trung vị. Các giao dịch cùng tọa độ được giữ trong cùng một fold.
- Huấn luyện mô hình v1 trên toàn bộ 344 giao dịch Train và lưu thành `models/linear_regression_v1.joblib`. Nạp lại file mô hình để dự đoán và tính sai số trên tập Test.
- Lưu mã và kết quả chạy trên Colab trong [notebook hồi quy tuyến tính](../notebooks/02_linear_regression.ipynb).

## Kết quả

| Phương pháp | Tập đánh giá | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Dự đoán trung vị | Validation 5 fold | 10,60 | 13,58 | −0,036 |
| Hồi quy tuyến tính v1 | Validation 5 fold | 6,72 | 9,48 | 0,495 |
| Hồi quy tuyến tính v1 | Test (70 giao dịch) | 6,05 | 8,37 | 0,666 |

MAE và RMSE tính theo đơn vị 10.000 TWD/ping. Trên cùng 5 fold, v1 giảm MAE khoảng 37% so với dự đoán trung vị. MAE trên Test tương đương sai lệch tuyệt đối trung bình khoảng 60.500 TWD/ping. Nhóm dùng v1 làm mốc so sánh cho các thí nghiệm tiếp theo.

## Việc tiếp theo

- Phân tích sai số validation theo mức giá và khoảng cách tới MRT. Ghi số giao dịch của từng nhóm khi báo cáo MAE.
- Thử `log1p` cho khoảng cách tới MRT và so sánh MAE, RMSE với v1 trên cùng 5 fold của Train. Dùng validation để chọn cấu hình trước khi đánh giá trên Test.
