/** Các hàm dựng giao diện (HTML) cho từng bảng kết quả và thẻ dự đoán. */

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function renderNormalizeResult(data) {
  const rows = data.summary
    .map(
      (r) => `<tr>
        <td>${escapeHtml(r.column)}</td>
        <td>${r.raw_min}</td>
        <td>${r.raw_max}</td>
        <td>${r.norm_min}</td>
        <td>${r.norm_max}</td>
      </tr>`
    )
    .join("");

  return `
    <p class="meta-text">
      Tổng số dòng: <strong>${data.total_rows}</strong> ·
      Tập Train: <strong>${data.train_rows}</strong> ·
      Tập Test: <strong>${data.test_rows}</strong> ·
      Thời gian: <strong>${data.elapsed_ms} ms</strong>
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Cột dữ liệu</th><th>Min gốc</th><th>Max gốc</th><th>Min [0,1]</th><th>Max [0,1]</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <details>
      <summary>Xem log chạy chi tiết</summary>
      <pre>${escapeHtml(data.log)}</pre>
    </details>
  `;
}

function renderKnnFinalResult(data) {
  const bestIdx = data.stages.reduce(
    (best, row, idx, arr) => (row.cv_rmse_norm < arr[best].cv_rmse_norm ? idx : best),
    0
  );
  const rows = data.stages
    .map(
      (s, i) => `<tr class="${i === bestIdx ? "row-highlight" : ""}">
        <td>${escapeHtml(s.version)}</td>
        <td>${escapeHtml(s.config)}</td>
        <td>${s.cv_rmse_norm.toFixed(4)}</td>
        <td>${s.test_rmse_norm.toFixed(4)}</td>
        <td>${s.test_rmse.toFixed(4)}</td>
        <td>${s.test_mae.toFixed(4)}</td>
      </tr>`
    )
    .join("");

  return `
    <p class="meta-text">
      Hoàn tất <code>src/KNN_Final.py</code> trong <strong>${data.elapsed_ms} ms</strong> ·
      Đã lưu <code>models/knn_final.joblib</code> (${data.model_file.size_kb} KB)
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Phiên bản</th><th>Cấu hình</th><th>CV RMSE [0, 1]</th><th>Test RMSE [0, 1]</th><th>Test RMSE (gốc)</th><th>Test MAE (gốc)</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <details>
      <summary>Xem log chạy chi tiết</summary>
      <pre>${escapeHtml(data.log)}</pre>
    </details>
  `;
}

function renderRmseOptResult(data) {
  const bestK = data.best ? data.best.k : null;
  const rows = data.k_table
    .map(
      (r) => `<tr class="${r.k === bestK ? "row-highlight" : ""}">
        <td>K = ${r.k}${r.k === bestK ? " (Tối ưu)" : ""}</td>
        <td>${r.rmse_norm.toFixed(4)}</td>
      </tr>`
    )
    .join("");

  return `
    <p class="meta-text">
      Hoàn tất <code>src/RMSE_Optimized.py</code> trong <strong>${data.elapsed_ms} ms</strong> ·
      Tối ưu: <strong>K = ${bestK} (RMSE = ${data.best ? data.best.rmse_norm.toFixed(4) : "-"} thang [0, 1])</strong> ·
      Đã lưu <code>models/knn_rmse_optimized.joblib</code> (${data.model_file.size_kb} KB)
    </p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Tham số K</th><th>RMSE Test (thang [0, 1])</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <details>
      <summary>Xem log chạy chi tiết</summary>
      <pre>${escapeHtml(data.log)}</pre>
    </details>
  `;
}

function buildModelCard(res, isWinner) {
  if (!res.available) {
    return `<div class="result-box"><h3>${escapeHtml(res.name || "Mô hình")}</h3><p class="meta-text">${escapeHtml(res.error)}</p></div>`;
  }

  let compareHtml = "";
  if (res.comparison) {
    const c = res.comparison;
    const sign = c.diff >= 0 ? "+" : "";
    compareHtml = `
      <div class="compare-list">
        <div><span>Giá thực tế:</span><strong>${c.actual_price.toFixed(2)}</strong></div>
        <div><span>Chênh lệch (Dự đoán − Thật):</span><strong>${sign}${c.diff.toFixed(2)}</strong></div>
        <div><span>Sai số tuyệt đối:</span><strong>${c.abs_error.toFixed(2)}</strong></div>
        <div><span>Sai số phần trăm:</span><strong>${c.error_pct.toFixed(2)}%</strong></div>
        <div><span>Tỉ lệ đúng:</span><strong>${c.accuracy_pct.toFixed(2)}%</strong></div>
      </div>
    `;
  }

  const normLine =
    res.predicted_norm !== undefined
      ? `<p class="meta-text">Giá trị chuẩn hoá [0, 1]: ${res.predicted_norm.toFixed(4)}</p>`
      : "";
  const winnerTag = isWinner ? ' <span class="badge badge-ok">Sát giá thật hơn</span>' : "";

  return `
    <div class="result-box ${isWinner ? "winner" : ""}">
      <h3>${escapeHtml(res.name)}${winnerTag}</h3>
      <div class="price-value">${res.predicted_price.toFixed(2)} <span style="font-size:13px;font-weight:400;">× 10.000 TWD/ping</span></div>
      <p class="meta-text">Cấu hình: ${escapeHtml(res.config_summary)}</p>
      ${normLine}
      ${compareHtml}
    </div>
  `;
}

function renderPredictResult(data) {
  const finalCard = buildModelCard(data.knn_final, data.closer_model === "knn_final");
  const rmseCard = buildModelCard(data.rmse_optimized, data.closer_model === "rmse_optimized");

  let note = "";
  if (data.knn_final.available && data.rmse_optimized.available) {
    const gap = Math.abs(data.knn_final.predicted_price - data.rmse_optimized.predicted_price).toFixed(2);
    note = `<p class="meta-text" style="margin-top:10px;">Độ chênh lệch giữa 2 mô hình: <strong>${gap}</strong> (10.000 TWD/ping).</p>`;
  }

  return `<div class="result-grid">${finalCard}${rmseCard}</div>${note}`;
}

window.AppRender = {
  renderNormalizeResult,
  renderKnnFinalResult,
  renderRmseOptResult,
  renderPredictResult,
};
