"""Chạy quy trình chuẩn hoá dữ liệu và huấn luyện 2 phiên bản KNN."""

from datetime import datetime
from pathlib import Path
import re
import subprocess
import time

import pandas as pd

from app.config import (
    DATA_DIR,
    KNN_FINAL_MODEL,
    NORM_CSV,
    PROJECT_ROOT,
    PYTHON_BIN,
    RAW_CSV,
    RMSE_OPT_MODEL,
)


def _run_script(args: list[str]) -> tuple[str, float]:
    """Chạy script Python con từ thư mục gốc dự án và trả về (stdout, elapsed_ms)."""
    start = time.perf_counter()
    proc = subprocess.run(
        [PYTHON_BIN, "-X", "utf8", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    output = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        raise RuntimeError(err or output or f"Lệnh thất bại với mã {proc.returncode}")
    return output, round(elapsed_ms, 1)


def _file_meta(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False, "size_kb": None, "updated_at": None}
    stat = path.stat()
    return {
        "exists": True,
        "size_kb": round(stat.st_size / 1024.0, 1),
        "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime("%H:%M:%S %d/%m/%Y"),
    }


def get_system_status() -> dict:
    """Trả về trạng thái file dữ liệu chuẩn hoá và 2 file model .joblib."""
    raw_df = pd.read_csv(RAW_CSV)
    numeric_cols = [c for c in raw_df.columns if c != "No"]
    bounds = {
        col: {"min": round(float(raw_df[col].min()), 5), "max": round(float(raw_df[col].max()), 5)}
        for col in numeric_cols
    }
    return {
        "rows_total": int(len(raw_df)),
        "normalized_csv": _file_meta(NORM_CSV),
        "models": {
            "knn_final": _file_meta(KNN_FINAL_MODEL),
            "rmse_optimized": _file_meta(RMSE_OPT_MODEL),
        },
        "bounds": bounds,
    }


def run_normalize_pipeline() -> dict:
    """Chạy normalize_data.py và preprocessing.py --source normalized."""
    out_norm, ms_norm = _run_script(["src/normalize_data.py"])
    out_split, ms_split = _run_script(["src/preprocessing.py", "--source", "normalized"])

    raw_df = pd.read_csv(RAW_CSV)
    norm_df = pd.read_csv(NORM_CSV)
    cols = [c for c in raw_df.columns if c != "No"]

    summary = [
        {
            "column": col,
            "raw_min": round(float(raw_df[col].min()), 5),
            "raw_max": round(float(raw_df[col].max()), 5),
            "norm_min": round(float(norm_df[col].min()), 4),
            "norm_max": round(float(norm_df[col].max()), 4),
        }
        for col in cols
    ]
    preview = norm_df.head(5).round(4).to_dict(orient="records")
    train_rows = len((DATA_DIR / "X_train.txt").read_text(encoding="utf-8").splitlines()) - 1
    test_rows = len((DATA_DIR / "X_test.txt").read_text(encoding="utf-8").splitlines()) - 1

    return {
        "elapsed_ms": round(ms_norm + ms_split, 1),
        "total_rows": int(len(norm_df)),
        "train_rows": train_rows,
        "test_rows": test_rows,
        "summary": summary,
        "preview": preview,
        "log": f"--- normalize_data.py ({ms_norm} ms) ---\n{out_norm}\n\n--- preprocessing.py ({ms_split} ms) ---\n{out_split}",
    }


def run_train_knn_final() -> dict:
    """Chạy src/KNN_Final.py và trích bảng kết quả v0 -> v2 (RMSE chuẩn hoá & đơn vị gốc)."""
    output, elapsed_ms = _run_script(["src/KNN_Final.py"])
    stages = []
    pattern = re.compile(
        r"^(v\d\s+\(.+\))\s+((?:minmax|standard|robust),.+?)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)$"
    )
    for line in output.splitlines():
        m = pattern.match(line.strip())
        if m:
            stages.append({
                "version": m.group(1),
                "config": m.group(2).strip(),
                "cv_rmse_norm": float(m.group(3)),
                "test_rmse_norm": float(m.group(4)),
                "test_rmse": float(m.group(5)),
                "test_mae": float(m.group(6)),
            })

    return {
        "model_key": "knn_final",
        "elapsed_ms": elapsed_ms,
        "stages": stages,
        "model_file": _file_meta(KNN_FINAL_MODEL),
        "log": output,
    }


def run_train_rmse_optimized() -> dict:
    """Chạy src/RMSE_Optimized.py và trích bảng RMSE theo K=1..20."""
    output, elapsed_ms = _run_script(["src/RMSE_Optimized.py"])
    k_rows = []
    for line in output.splitlines():
        m = re.match(r"^K=(\d+)\s+(\d+\.\d+)$", line.strip())
        if m:
            k_rows.append({"k": int(m.group(1)), "rmse_norm": float(m.group(2))})

    best_row = min(k_rows, key=lambda r: r["rmse_norm"]) if k_rows else None
    return {
        "model_key": "rmse_optimized",
        "elapsed_ms": elapsed_ms,
        "best": best_row,
        "k_table": k_rows,
        "model_file": _file_meta(RMSE_OPT_MODEL),
        "log": output,
    }
