"""Định tuyến HTTP gọn nhẹ giữa giao diện tĩnh và các service xử lý."""

from http.server import BaseHTTPRequestHandler
import json
import mimetypes
from pathlib import Path
from urllib.parse import urlparse

from app.config import STATIC_DIR
from app.pipeline_service import (
    get_system_status,
    run_normalize_pipeline,
    run_train_knn_final,
    run_train_rmse_optimized,
)
from app.predict_service import get_random_test_sample, parse_and_predict


class AppRequestHandler(BaseHTTPRequestHandler):
    """Xử lý request API (JSON) và phục vụ tệp tĩnh trong app/static."""

    def log_message(self, format: str, *args) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Không tìm thấy tệp."}, status=404)
            return
        content = file_path.read_bytes()
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript")):
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/status":
                self._send_json(get_system_status())
                return
            if path == "/api/sample":
                self._send_json(get_random_test_sample())
                return

            rel = "index.html" if path == "/" else path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())):
                self._send_json({"error": "Đường dẫn không hợp lệ."}, status=403)
                return
            self._send_file(target)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/normalize":
                self._send_json(run_normalize_pipeline())
                return
            if path == "/api/train/knn-final":
                self._send_json(run_train_knn_final())
                return
            if path == "/api/train/rmse-optimized":
                self._send_json(run_train_rmse_optimized())
                return
            if path == "/api/predict":
                payload = self._read_json_body()
                self._send_json(parse_and_predict(payload))
                return
            self._send_json({"error": f"Không hỗ trợ endpoint: {path}"}, status=404)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)
