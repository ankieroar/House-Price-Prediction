/** Gắn sự kiện tương tác người dùng và điều phối gọi API / hiển thị kết quả. */

const el = (id) => document.getElementById(id);

function setFeedback(elementId, message, type = "") {
  const box = el(elementId);
  if (!message) {
    box.className = "feedback hidden";
    box.textContent = "";
    return;
  }
  box.className = `feedback ${type}`.trim();
  box.textContent = message;
}

function setPipelineButtonsDisabled(disabled) {
  ["btn-normalize", "btn-train-final", "btn-train-rmse"].forEach((id) => {
    el(id).disabled = disabled;
  });
}

function setBadge(id, meta, labelWhenReady) {
  const node = el(id);
  if (meta && meta.exists) {
    node.className = "badge badge-ok";
    node.textContent = `${labelWhenReady} (${meta.size_kb} KB · ${meta.updated_at})`;
  } else {
    node.className = "badge badge-warn";
    node.textContent = "Chưa có tệp";
  }
}

async function refreshStatus() {
  try {
    const status = await AppApi.getStatus();
    setBadge("status-norm", status.normalized_csv, "Đã chuẩn hoá");
    setBadge("status-knn-final", status.models.knn_final, "Sẵn sàng");
    setBadge("status-rmse-opt", status.models.rmse_optimized, "Sẵn sàng");

    document.querySelectorAll(".range-hint").forEach((hint) => {
      const col = hint.getAttribute("data-col");
      const b = status.bounds[col];
      if (b) hint.textContent = `Miền dữ liệu gốc: ${b.min} → ${b.max}`;
    });
  } catch (err) {
    setFeedback("pipeline-feedback", `Lỗi kiểm tra trạng thái: ${err.message}`, "error");
  }
}

async function handlePipelineAction(label, apiFn, renderer) {
  setPipelineButtonsDisabled(true);
  setFeedback("pipeline-feedback", `Đang chạy: ${label}...`);
  try {
    const data = await apiFn();
    setFeedback("pipeline-feedback", `${label} hoàn tất (${data.elapsed_ms} ms).`, "success");
    el("pipeline-output").innerHTML = renderer(data);
    await refreshStatus();
  } catch (err) {
    setFeedback("pipeline-feedback", `Lỗi khi ${label.toLowerCase()}: ${err.message}`, "error");
  } finally {
    setPipelineButtonsDisabled(false);
  }
}

el("btn-refresh-status").addEventListener("click", refreshStatus);
el("btn-normalize").addEventListener("click", () =>
  handlePipelineAction("Chuẩn hoá dữ liệu", AppApi.runNormalize, AppRender.renderNormalizeResult)
);
el("btn-train-final").addEventListener("click", () =>
  handlePipelineAction("Huấn luyện KNN Final", AppApi.trainKnnFinal, AppRender.renderKnnFinalResult)
);
el("btn-train-rmse").addEventListener("click", () =>
  handlePipelineAction("Huấn luyện RMSE Optimized", AppApi.trainRmseOpt, AppRender.renderRmseOptResult)
);

el("btn-sample").addEventListener("click", async () => {
  try {
    const sample = await AppApi.getSample();
    ["x1", "x2", "x3", "x4", "x5", "x6"].forEach((k) => {
      el(`input-${k}`).value = sample[k];
    });
    el("input-actual").value = sample.actual_price;
    setFeedback(
      "predict-feedback",
      `Đã điền giao dịch mẫu #${sample.row_index} từ tập Test (giá thật = ${sample.actual_price}). Bấm "Dự đoán bằng 2 mô hình" để xem đối chiếu.`
    );
  } catch (err) {
    setFeedback("predict-feedback", `Không lấy được mẫu Test: ${err.message}`, "error");
  }
});

el("btn-clear").addEventListener("click", () => {
  el("predict-form").reset();
  setFeedback("predict-feedback", "");
  el("predict-output").innerHTML = "";
});

el("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    x1: el("input-x1").value,
    x2: el("input-x2").value,
    x3: el("input-x3").value,
    x4: el("input-x4").value,
    x5: el("input-x5").value,
    x6: el("input-x6").value,
    actual_price: el("input-actual").value,
  };
  el("btn-predict").disabled = true;
  setFeedback("predict-feedback", "Đang dự đoán bằng 2 mô hình...");
  try {
    const data = await AppApi.predict(payload);
    setFeedback("predict-feedback", "Dự đoán hoàn tất.", "success");
    el("predict-output").innerHTML = AppRender.renderPredictResult(data);
  } catch (err) {
    setFeedback("predict-feedback", err.message, "error");
  } finally {
    el("btn-predict").disabled = false;
  }
});

refreshStatus();
