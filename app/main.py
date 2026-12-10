"""Local FastAPI Web Application for Hybrid Prior-Guided Document Shadow Removal."""

from __future__ import annotations

import base64
import json
import sys
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auto_crop import detect_document, scan_document
from src.inference import ShadowRemovalONNX
from src.ocr_pdf import evaluate_ocr_and_pdf, is_tesseract_available

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_STORED_JOBS = 10
MAX_PROCESS_SIDE = 3200

app = FastAPI(title="PCVK Kelompok 2 — Document Shadow Removal", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_ENGINE = ShadowRemovalONNX()
_PDF_STORE: OrderedDict[str, bytes] = OrderedDict()


def _decode_upload_rgb(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid atau gagal didekode.")
    h, w = bgr.shape[:2]
    if max(h, w) > MAX_PROCESS_SIDE:
        scale = MAX_PROCESS_SIDE / float(max(h, w))
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_rgb_b64(img_rgb: np.ndarray, max_preview_side: int | None = None, quality: int = 92) -> str:
    h, w = img_rgb.shape[:2]
    vis = img_rgb
    if max_preview_side is not None and max(h, w) > max_preview_side:
        scale = max_preview_side / float(max(h, w))
        vis = cv2.resize(img_rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Gagal mengenkode pratinjau gambar.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _store_pdf(job_id: str, pdf_bytes: bytes) -> None:
    _PDF_STORE[job_id] = pdf_bytes
    _PDF_STORE.move_to_end(job_id)
    while len(_PDF_STORE) > MAX_STORED_JOBS:
        _PDF_STORE.popitem(last=False)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return {
        "is_onnx_loaded": _ENGINE.is_onnx_loaded,
        "backend": _ENGINE.backend,
        "onnx_path": str(_ENGINE.onnx_path),
        "ocr_available": is_tesseract_available(),
        "upsample_modes": ["gain_lab", "additive_rgb", "gain_rgb"],
    }


@app.post("/api/detect-corners")
async def detect_corners(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    img_rgb = _decode_upload_rgb(raw)
    t0 = time.perf_counter()
    corners, info = detect_document(img_rgb)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    h, w = img_rgb.shape[:2]
    return {
        "corners": corners.round(1).tolist(),
        "info": info,
        "width": w,
        "height": h,
        "latency_ms": round(dt_ms, 2),
    }


@app.post("/api/process")
async def process_document(
    file: UploadFile = File(...),
    auto_crop: bool = Form(True),
    manual_pts: str | None = Form(None),
    upsample_mode: str = Form("gain_lab"),
    run_ocr: bool = Form(True),
    lang: str = Form("ind+eng"),
) -> dict[str, Any]:
    raw = await file.read()
    img_rgb = _decode_upload_rgb(raw)

    parsed_pts = None
    if manual_pts:
        try:
            parsed_pts = json.loads(manual_pts)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Format manual_pts tidak valid: {exc}") from exc

    t_crop0 = time.perf_counter()
    try:
        cropped_rgb, crop_info = scan_document(img_rgb, auto_crop=auto_crop, manual_pts=parsed_pts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t_crop_ms = (time.perf_counter() - t_crop0) * 1000.0

    try:
        res = _ENGINE.process_full_image(cropped_rgb, upsample_mode=upsample_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out_rgb = res["output_rgb"]
    if run_ocr:
        ocr_res = evaluate_ocr_and_pdf(out_rgb, lang=lang)
    else:
        ocr_res = evaluate_ocr_and_pdf(out_rgb, lang="__disabled__") if False else {
            "text": "(OCR dinonaktifkan oleh pengguna)",
            "pdf_bytes": _fallback_pdf(out_rgb),
            "latency_ms": 0.0,
            "ocr_available": is_tesseract_available(),
            "searchable_pdf": False,
            "note": "OCR dilewati; PDF berisi citra bebas bayangan resolusi penuh.",
        }

    job_id = uuid.uuid4().hex[:12]
    _store_pdf(job_id, ocr_res["pdf_bytes"])

    timings = {
        "auto_crop": round(t_crop_ms, 2),
        **res["timings_ms"],
        "ocr_pdf": round(float(ocr_res["latency_ms"]), 2),
    }
    timings["total"] = round(sum(timings.values()), 2)

    return {
        "job_id": job_id,
        "before_b64": _encode_rgb_b64(cropped_rgb),
        "after_b64": _encode_rgb_b64(out_rgb),
        "prior_b64": _encode_rgb_b64(res["prior_vis_rgb"], max_preview_side=900, quality=88),
        "crop_info": crop_info,
        "output_size": [int(out_rgb.shape[1]), int(out_rgb.shape[0])],
        "ocr_text": ocr_res["text"],
        "ocr_available": bool(ocr_res["ocr_available"]),
        "searchable_pdf": bool(ocr_res["searchable_pdf"]),
        "ocr_note": ocr_res["note"],
        "backend": res["backend"],
        "is_onnx_loaded": bool(res["is_onnx_loaded"]),
        "timings_ms": timings,
    }


def _fallback_pdf(img_rgb: np.ndarray) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img_rgb.astype(np.uint8), mode="RGB").save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


@app.get("/api/download-pdf/{job_id}")
async def download_pdf(job_id: str) -> Response:
    pdf_bytes = _PDF_STORE.get(job_id)
    if pdf_bytes is None:
        raise HTTPException(status_code=404, detail="Hasil PDF tidak ditemukan atau sudah kedaluwarsa.")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="dokumen_bebas_bayangan.pdf"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
