# Báo cáo tiến độ tuần 1 — Chuẩn bị dữ liệu

Cập nhật ngày 28/11/2026. Nhóm đã đọc và kiểm tra dữ liệu giao dịch, tạo hai tập Train/Test theo tọa độ và gộp phần kiểm tra môi trường với phần tiền xử lý vào một notebook.

## Công việc đã hoàn thành

- Giữ một file CSV nguồn gồm **414 giao dịch và 8 cột**. Sáu cột X1–X6 là đặc trưng đầu vào, cột Y là đơn giá giao dịch (10.000 TWD/ping) và cột `No` dùng để tra cứu. [Dữ liệu gốc](../data/real_estate.csv)
- Chuyển các cột cần dùng sang số, kiểm tra dữ liệu thiếu, vô hạn, ngoài phạm vi và bản sao trùng cả sáu đặc trưng lẫn giá. Kết quả có **0 dòng không hợp lệ, 0 bản sao bị loại, giữ đủ 414 giao dịch**. Giữ các giao dịch cùng đặc trưng nhưng khác giá. [Mã tiền xử lý](../src/preprocessing.py)
- Gộp phần kiểm tra phiên bản Python và thư viện, đọc CSV, hiển thị toàn bộ Train/Test và phân tích bước đầu trên Train. Notebook có biểu đồ phân bố đơn giá, khoảng cách đến MRT và bảng tương quan Pearson, Spearman. [Notebook chuẩn bị dữ liệu](../notebooks/01_data_preparation.ipynb)
- Chạy kiểm tra các ô trên Windows bằng IPython. Bốn biến `X_train`, `y_train`, `X_test` và `y_test` khớp với kết quả trước khi chuyển hàm sang `src/preprocessing.py`.

## Kết quả chia dữ liệu

Nhóm dùng `GroupShuffleSplit` với seed 42, chọn khoảng 20% số nhóm tọa độ cho Test. Test có 52 trong 259 tọa độ, tương ứng **70 trong 414 giao dịch (16,9%)**. Hai tập có **0 tọa độ chung**.

| Tập | Giao dịch | Tọa độ | Kích thước X | Kích thước y |
| --- | ---: | ---: | --- | --- |
| Train | 344 | 207 | (344, 6) | (344,) |
| Test | 70 | 52 | (70, 6) | (70,) |

## Cách chạy lại

Nếu cần tạo môi trường theo đề bài, chạy các lệnh sau trong Miniconda Prompt.

```shell
conda create -n realestate python=3.12 pip -y
conda activate realestate
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 matplotlib ipykernel
```

Mở notebook trong VS Code, chọn kernel `realestate` và bấm **Run All**. Nếu dùng terminal để demo, chạy `python -X utf8 -m src.preprocessing` từ thư mục gốc để xem tóm tắt và xuất toàn bộ hai bảng ra `data/train.txt` và `data/test.txt`. [Notebook chuẩn bị dữ liệu](../notebooks/01_data_preparation.ipynb)

## Việc tiếp theo

- Xác nhận notebook chạy trong môi trường Miniconda và lưu output để trình bày.
- Tiếp tục phân tích tập Train ở tuần 2 và chuẩn bị kiểm định chéo theo nhóm tọa độ. Dùng tập Test để đánh giá cuối sau khi đã chốt mô hình.
