const state = {
  file: null,
  imageEl: null,
  imgWidth: 0,
  imgHeight: 0,
  autoCorners: null,
  corners: null,
  dragIdx: -1,
  scaleX: 1,
  scaleY: 1,
  webcamStream: null,
  zoom1to1: false,
};

const els = {
  modelBadge: document.getElementById("modelBadge"),
  ocrBadge: document.getElementById("ocrBadge"),
  fileInput: document.getElementById("fileInput"),
  webcamToggleBtn: document.getElementById("webcamToggleBtn"),
  webcamBox: document.getElementById("webcamBox"),
  webcamVideo: document.getElementById("webcamVideo"),
  captureBtn: document.getElementById("captureBtn"),
  closeWebcamBtn: document.getElementById("closeWebcamBtn"),
  autoCropToggle: document.getElementById("autoCropToggle"),
  useManualToggle: document.getElementById("useManualToggle"),
  confidenceBadge: document.getElementById("confidenceBadge"),
  cornerCanvas: document.getElementById("cornerCanvas"),
  canvasPlaceholder: document.getElementById("canvasPlaceholder"),
  redetectBtn: document.getElementById("redetectBtn"),
  resetCornersBtn: document.getElementById("resetCornersBtn"),
  upsampleMode: document.getElementById("upsampleMode"),
  runOcrToggle: document.getElementById("runOcrToggle"),
  processBtn: document.getElementById("processBtn"),
  errorMsg: document.getElementById("errorMsg"),
  zoomToggleBtn: document.getElementById("zoomToggleBtn"),
  downloadPdfBtn: document.getElementById("downloadPdfBtn"),
  compareViewport: document.getElementById("compareViewport"),
  compareStage: document.getElementById("compareStage"),
  beforeClip: document.getElementById("beforeClip"),
  beforeImg: document.getElementById("beforeImg"),
  afterImg: document.getElementById("afterImg"),
  sliderLine: document.getElementById("sliderLine"),
  sliderControl: document.getElementById("sliderControl"),
  compareSlider: document.getElementById("compareSlider"),
  resultPlaceholder: document.getElementById("resultPlaceholder"),
  priorImg: document.getElementById("priorImg"),
  priorPlaceholder: document.getElementById("priorPlaceholder"),
  ocrNote: document.getElementById("ocrNote"),
  ocrText: document.getElementById("ocrText"),
  copyOcrBtn: document.getElementById("copyOcrBtn"),
  timingsBar: document.getElementById("timingsBar"),
};

function showError(msg) {
  if (!msg) {
    els.errorMsg.classList.add("hidden");
    els.errorMsg.textContent = "";
    return;
  }
  els.errorMsg.textContent = msg;
  els.errorMsg.classList.remove("hidden");
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    els.modelBadge.textContent = data.is_onnx_loaded
      ? `Model: ${data.backend}`
      : "Model: Classical PCD Fallback (taruh weights/hybrid_4ch.onnx)";
    els.modelBadge.className = `pill ${data.is_onnx_loaded ? "ok" : "warn"}`;

    els.ocrBadge.textContent = data.ocr_available
      ? "OCR: Tesseract 5 Siap"
      : "OCR: Fallback PDF Gambar (Tesseract belum terpasang)";
    els.ocrBadge.className = `pill ${data.ocr_available ? "ok" : "warn"}`;
  } catch {
    els.modelBadge.textContent = "Server tidak merespons";
    els.modelBadge.className = "pill warn";
  }
}

function defaultCorners(w, h) {
  const mx = Math.round(w * 0.05);
  const my = Math.round(h * 0.05);
  return [
    [mx, my],
    [w - 1 - mx, my],
    [w - 1 - mx, h - 1 - my],
    [mx, h - 1 - my],
  ];
}

function drawCornerOverlay() {
  const canvas = els.cornerCanvas;
  const img = state.imageEl;
  if (!img) return;

  const maxW = 420;
  const maxH = 360;
  const scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
  const cw = Math.max(120, Math.round(img.naturalWidth * scale));
  const ch = Math.max(120, Math.round(img.naturalHeight * scale));
  canvas.width = cw;
  canvas.height = ch;
  state.scaleX = cw / img.naturalWidth;
  state.scaleY = ch / img.naturalHeight;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(img, 0, 0, cw, ch);

  if (!els.autoCropToggle.checked || !state.corners) return;

  const pts = state.corners.map(([x, y]) => [x * state.scaleX, y * state.scaleY]);
  ctx.save();
  ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
  ctx.beginPath();
  ctx.rect(0, 0, cw, ch);
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 3; i >= 0; i--) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.fill("evenodd");

  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  pts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.closePath();
  ctx.stroke();

  const labels = ["TL", "TR", "BR", "BL"];
  pts.forEach(([x, y], idx) => {
    ctx.fillStyle = idx === state.dragIdx ? "#f59e0b" : "#10b981";
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.fillStyle = "#ffffff";
    ctx.fillText(labels[idx], Math.min(cw - 20, x + 9), Math.max(14, y - 8));
  });
  ctx.restore();
}

async function detectCornersForCurrentFile() {
  if (!state.file) return;
  showError("");
  const fd = new FormData();
  fd.append("file", state.file);

  try {
    const res = await fetch("/api/detect-corners", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Deteksi sudut gagal");
    state.imgWidth = data.width;
    state.imgHeight = data.height;
    state.autoCorners = data.corners.map((p) => [...p]);
    state.corners = data.corners.map((p) => [...p]);

    const conf = Boolean(data.info?.confident);
    els.confidenceBadge.classList.remove("hidden", "ok", "warn");
    els.confidenceBadge.classList.add(conf ? "ok" : "warn");
    els.confidenceBadge.textContent = conf
      ? `Auto-Crop Yakin (${data.info.method})`
      : "Kurang Yakin — Silakan Geser 4 Titik Sudut";
    els.useManualToggle.checked = !conf;
    drawCornerOverlay();
  } catch (err) {
    state.corners = defaultCorners(state.imgWidth || 800, state.imgHeight || 600);
    drawCornerOverlay();
    showError(err.message);
  }
}

function loadImageFile(file) {
  state.file = file;
  showError("");
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    state.imageEl = img;
    state.imgWidth = img.naturalWidth;
    state.imgHeight = img.naturalHeight;
    els.canvasPlaceholder.classList.add("hidden");
    els.redetectBtn.disabled = false;
    els.resetCornersBtn.disabled = false;
    els.processBtn.disabled = false;
    if (els.autoCropToggle.checked) {
      await detectCornersForCurrentFile();
    } else {
      state.corners = defaultCorners(img.naturalWidth, img.naturalHeight);
      drawCornerOverlay();
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

els.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) loadImageFile(file);
});

els.autoCropToggle.addEventListener("change", () => {
  if (!els.autoCropToggle.checked) {
    els.confidenceBadge.classList.add("hidden");
  } else if (state.file && !state.autoCorners) {
    detectCornersForCurrentFile();
  }
  drawCornerOverlay();
});

els.redetectBtn.addEventListener("click", detectCornersForCurrentFile);

els.resetCornersBtn.addEventListener("click", () => {
  if (state.autoCorners) {
    state.corners = state.autoCorners.map((p) => [...p]);
    drawCornerOverlay();
  }
});

function canvasPointToImage(evt) {
  const rect = els.cornerCanvas.getBoundingClientRect();
  const cx = ((evt.clientX - rect.left) * els.cornerCanvas.width) / rect.width;
  const cy = ((evt.clientY - rect.top) * els.cornerCanvas.height) / rect.height;
  return {
    cx,
    cy,
    ix: Math.max(0, Math.min(state.imgWidth - 1, cx / state.scaleX)),
    iy: Math.max(0, Math.min(state.imgHeight - 1, cy / state.scaleY)),
  };
}

els.cornerCanvas.addEventListener("pointerdown", (evt) => {
  if (!state.corners || !els.autoCropToggle.checked) return;
  const { cx, cy } = canvasPointToImage(evt);
  let bestIdx = -1;
  let bestDist = 26;
  state.corners.forEach(([x, y], idx) => {
    const d = Math.hypot(x * state.scaleX - cx, y * state.scaleY - cy);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = idx;
    }
  });
  if (bestIdx !== -1) {
    state.dragIdx = bestIdx;
    els.cornerCanvas.setPointerCapture(evt.pointerId);
    drawCornerOverlay();
  }
});

els.cornerCanvas.addEventListener("pointermove", (evt) => {
  if (state.dragIdx < 0 || !state.corners) return;
  const { ix, iy } = canvasPointToImage(evt);
  state.corners[state.dragIdx] = [Math.round(ix), Math.round(iy)];
  els.useManualToggle.checked = true;
  drawCornerOverlay();
});

els.cornerCanvas.addEventListener("pointerup", () => {
  state.dragIdx = -1;
  drawCornerOverlay();
});

els.webcamToggleBtn.addEventListener("click", async () => {
  showError("");
  try {
    state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    els.webcamVideo.srcObject = state.webcamStream;
    els.webcamBox.classList.remove("hidden");
  } catch (err) {
    showError(`Kamera tidak tersedia: ${err.message}. Gunakan tombol Pilih / Foto Dokumen.`);
  }
});

function stopWebcam() {
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  els.webcamBox.classList.add("hidden");
}

els.closeWebcamBtn.addEventListener("click", stopWebcam);

els.captureBtn.addEventListener("click", () => {
  const v = els.webcamVideo;
  if (!v.videoWidth) return;
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(
    (blob) => {
      if (blob) {
        loadImageFile(new File([blob], "webcam_capture.jpg", { type: "image/jpeg" }));
        stopWebcam();
      }
    },
    "image/jpeg",
    0.95
  );
});

function syncCompareSlider() {
  const pct = Number(els.compareSlider.value);
  els.beforeClip.style.width = `${pct}%`;
  els.sliderLine.style.left = `${pct}%`;
  if (els.afterImg.clientWidth > 0) {
    els.beforeImg.style.width = `${els.afterImg.clientWidth}px`;
    els.beforeImg.style.height = `${els.afterImg.clientHeight}px`;
  }
}

els.compareSlider.addEventListener("input", syncCompareSlider);
window.addEventListener("resize", syncCompareSlider);

els.zoomToggleBtn.addEventListener("click", () => {
  state.zoom1to1 = !state.zoom1to1;
  els.compareViewport.classList.toggle("zoom-1to1", state.zoom1to1);
  els.zoomToggleBtn.textContent = state.zoom1to1 ? "Fit Layar" : "Zoom 1:1";
  requestAnimationFrame(syncCompareSlider);
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    requestAnimationFrame(syncCompareSlider);
  });
});

els.copyOcrBtn.addEventListener("click", async () => {
  if (!els.ocrText.value) return;
  await navigator.clipboard.writeText(els.ocrText.value);
  els.copyOcrBtn.textContent = "Tersalin";
  setTimeout(() => (els.copyOcrBtn.textContent = "Salin Teks"), 1400);
});

els.processBtn.addEventListener("click", async () => {
  if (!state.file) return;
  showError("");
  els.processBtn.disabled = true;
  els.processBtn.textContent = "Memproses Dokumen...";

  const fd = new FormData();
  fd.append("file", state.file);
  fd.append("auto_crop", String(els.autoCropToggle.checked));
  fd.append("upsample_mode", els.upsampleMode.value);
  fd.append("run_ocr", String(els.runOcrToggle.checked));
  if (els.autoCropToggle.checked && els.useManualToggle.checked && state.corners) {
    fd.append("manual_pts", JSON.stringify(state.corners));
  }

  try {
    const res = await fetch("/api/process", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal memproses dokumen");

    els.resultPlaceholder.classList.add("hidden");
    els.compareStage.classList.remove("hidden");
    els.sliderControl.classList.remove("hidden");

    els.afterImg.onload = () => requestAnimationFrame(syncCompareSlider);
    els.beforeImg.src = data.before_b64;
    els.afterImg.src = data.after_b64;

    els.priorPlaceholder.classList.add("hidden");
    els.priorImg.classList.remove("hidden");
    els.priorImg.src = data.prior_b64;

    els.ocrText.value = data.ocr_text || "";
    els.ocrNote.textContent = data.ocr_note;
    els.copyOcrBtn.disabled = !data.ocr_text;

    els.zoomToggleBtn.disabled = false;
    els.downloadPdfBtn.href = `/api/download-pdf/${data.job_id}`;
    els.downloadPdfBtn.classList.remove("disabled");
    els.downloadPdfBtn.textContent = data.searchable_pdf ? "Unduh Searchable PDF" : "Unduh PDF";

    const t = data.timings_ms;
    els.timingsBar.innerHTML = [
      `Crop: ${t.auto_crop} ms`,
      `Prior PCD: ${t.prior_pcd} ms`,
      `Model: ${t.inference} ms`,
      `Upsampling: ${t.upsampling} ms`,
      `OCR/PDF: ${t.ocr_pdf} ms`,
      `Total: ${t.total} ms (${data.output_size[0]}x${data.output_size[1]})`,
    ]
      .map((label) => `<span class="pill ok">${label}</span>`)
      .join("");
  } catch (err) {
    showError(err.message);
  } finally {
    els.processBtn.disabled = false;
    els.processBtn.textContent = "Jalankan Penghilangan Bayangan";
  }
});

fetchStatus();
