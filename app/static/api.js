/** Gọi các API của máy chủ localhost. */

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Yêu cầu thất bại (HTTP ${res.status})`);
  }
  return data;
}

window.AppApi = {
  getStatus: () => requestJson("/api/status"),
  getSample: () => requestJson("/api/sample"),
  runNormalize: () => requestJson("/api/normalize", { method: "POST" }),
  trainKnnFinal: () => requestJson("/api/train/knn-final", { method: "POST" }),
  trainRmseOpt: () => requestJson("/api/train/rmse-optimized", { method: "POST" }),
  predict: (payload) =>
    requestJson("/api/predict", { method: "POST", body: JSON.stringify(payload) }),
};
