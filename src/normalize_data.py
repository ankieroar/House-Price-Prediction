
from pathlib import Path

import pandas as pd

# 1. Xác định đường dẫn
BASE_DIR = Path(__file__).resolve().parents[1]

input_path = BASE_DIR / "data" / "real_estate.csv"
output_path = BASE_DIR / "data" / "real_estate_normalized.csv"

# 2. Đọc dữ liệu gốc
df = pd.read_csv(input_path)

# 3. Sao chép dữ liệu
normalized_df = df.copy()

# 4. Lấy các cột dữ liệu số, bỏ cột No
numeric_columns = df.select_dtypes(include=["number"]).columns.drop("No")

# 5. Tìm xmax và xmin của từng cột
x_max = df[numeric_columns].max()
x_min = df[numeric_columns].min()
min_max = pd.DataFrame({"x_min": x_min, "x_max": x_max}).rename_axis("column")

# 6. Chuẩn hóa dữ liệu
for col in numeric_columns:
    if x_max[col] == x_min[col]:
        normalized_df[col] = 0
    else:
        normalized_df[col] = (
            (df[col] - x_min[col]) /
            (x_max[col] - x_min[col])
        )

print("Min/max theo từng cột trước khi chuẩn hóa:")
print(min_max.to_string())

# 7. Chỉ ghi CSV khi nội dung thay đổi.
csv_content = normalized_df.to_csv(index=False).encode("utf-8-sig")
try:
    if output_path.is_file() and output_path.read_bytes() == csv_content:
        save_message = "CSV đã có cùng dữ liệu chuẩn hóa:"
    else:
        output_path.write_bytes(csv_content)
        save_message = f"Đã lưu {len(normalized_df)} dòng vào"
except PermissionError as error:
    raise SystemExit(
        f"Không thể cập nhật {output_path}. Nếu file đang mở trong Excel "
        f"hoặc ứng dụng khác, hãy đóng file rồi chạy lại.\n{error}"
    ) from None

# 8. Cấu hình hiển thị trên màn hình
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.expand_frame_repr", False)

# 9. In thông tin dữ liệu
print("So dong du lieu:", len(normalized_df))

print("\nDU LIEU SAU KHI CHUAN HOA")

print("Kich thuoc du lieu:",
      normalized_df.shape)

print("So cot du lieu:",
      len(normalized_df.columns))

print("Ten cac cot:")
print(" ".join(normalized_df.columns.astype(str)))

# 10. In dữ liệu sau chuẩn hóa dưới dạng bảng rút gọn

print("\nDU LIEU SAU KHI CHUAN HOA")

# Lấy 5 dòng đầu và 5 dòng cuối
head = normalized_df.head(5)
tail = normalized_df.tail(5)

# Tạo dòng dấu ...
ellipsis = pd.DataFrame(
    [["..."] * len(normalized_df.columns)],
    columns=normalized_df.columns
)

# Ghép thành bảng hiển thị
display_df = pd.concat(
    [head, ellipsis, tail],
    ignore_index=True
)

# Đổi tên cột khi hiển thị cho gọn
display_df.columns = [
    "No", "X1", "X2", "X3",
    "X4", "X5", "X6", "Y"
]
print(display_df.to_string(index=False))

# 11. Thông báo trạng thái file
print(f"\n{save_message} {output_path}")
