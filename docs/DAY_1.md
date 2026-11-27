# Day 1 — Chuẩn bị dữ liệu và chia Train/Test

Ngày 28/11/2026, nhóm chuẩn bị dữ liệu để dự đoán đơn giá giao dịch (10.000 TWD/ping). Kết quả Day 1 là hai cặp đặc trưng và nhãn đã ghép đúng theo giao dịch. Việc đánh giá mô hình trên Test dành cho tuần 5.

## Môi trường và cách chạy lại

Lần kiểm tra dùng Windows, Python 3.12.1, pandas 2.2.3 và scikit-learn 1.8.0. Thư viện được cài bằng pip vào thư mục tạm và nạp qua PYTHONPATH. Máy chạy chưa xác nhận có Miniconda. Để tái lập theo công cụ trong đề Word, mở Miniconda Prompt tại thư mục dự án rồi chạy các lệnh sau.

```shell
conda create -n realestate python=3.12 pip -y
conda activate realestate
python -m pip install pandas==2.2.3 scikit-learn==1.8.0
python prepare_day1.py
```

## Lọc dữ liệu

Script đọc 414 dòng từ `data/real_estate.csv`, chuyển 8 cột sang kiểu số và kiểm tra từng dòng trước khi chia. Dòng thiếu, sai kiểu hoặc vô hạn bị loại. Mã thời gian và đơn giá phải dương, tuổi nhà và khoảng cách MRT phải từ 0 trở lên, số cửa hàng phải là số nguyên không âm, vĩ độ trong [−90, 90] và kinh độ trong [−180, 180].

Sau đó script giữ dòng đầu nếu cả sáu đặc trưng và giá trùng nhau, rồi kiểm tra ID có duy nhất hay không. Kết quả có **0 dòng sai quy tắc, 0 dòng trùng bị loại, giữ đủ 414 dòng**. Nhà mới có tuổi 0, khu vực có 0 cửa hàng và giao dịch cùng đặc trưng nhưng khác giá đều được giữ. Hai giá 7,6 và 117,5 cũng được giữ vì chưa có bằng chứng nhập sai. Bản sạch cũ có cùng tên cột, thứ tự dòng và giá trị số với bản gốc. Vì vậy dự án chỉ giữ một CSV nguồn. [real_estate.csv](../data/real_estate.csv)

## Chia và xem hai cặp X/y

Nhóm gom các dòng có cùng cặp vĩ độ và kinh độ, rồi dùng GroupShuffleSplit một lần với seed 42 và tỷ lệ Test 0,2 theo số nhóm. Cách này giúp kiểm tra dự đoán ở tọa độ chưa có trong Train. Trong 259 tọa độ, 52 tọa độ vào Test, tương ứng 70/414 giao dịch (16,9%). Hai tập có 0 tọa độ chung.

| Tập trong RAM | Giao dịch | Tọa độ | Kích thước X | Kích thước y |
| --- | ---: | ---: | --- | --- |
| Train | 344 | 207 | (344, 6) | (344,) |
| Test | 70 | 52 | (70, 6) | (70,) |

Hàm `prepare_splits()` trong `prepare_day1.py` tạo bốn biến trong RAM. X chứa sáu cột X1–X6 và y chứa cột `Y house price of unit area`. Chạy `python prepare_day1.py` để xem kích thước và năm giao dịch đầu của mỗi tập. Muốn dùng tiếp các biến trong cùng phiên Python hoặc notebook, gọi hàm từ thư mục dự án. [prepare_day1.py](../prepare_day1.py)

```python
from prepare_day1 import prepare_splits

X_train, y_train, X_test, y_test = prepare_splits()
```

Khi phiên Python kết thúc, chạy lại hàm để tái tạo phép chia với cùng dữ liệu và cấu hình. Các ngưỡng hoặc tham số tiền xử lý ở tuần 2 sẽ được học trên phần Train của từng lượt kiểm định.
