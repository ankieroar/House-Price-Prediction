"""Điểm khởi chạy máy chủ web cục bộ cho ứng dụng Dự đoán đơn giá nhà (KNN)."""

from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import HOST, PORT
from app.routes import AppRequestHandler


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AppRequestHandler)
    print(f"Đang chạy ứng dụng tại: http://{HOST}:{PORT}")
    print("Nhấn Ctrl + C để dừng máy chủ.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
