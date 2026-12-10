"""OCR extraction, Searchable PDF generation, and CER/WER evaluation helpers.

Automatically uses Tesseract 5 (via ``pytesseract``) and ``jiwer`` when installed,
with clean fallbacks (Pillow PDF export + pure-Python Levenshtein CER/WER) so the
local web app and evaluation utilities remain runnable even before Tesseract setup.
"""

from __future__ import annotations

import io
import re
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None

try:
    import jiwer
except ImportError:  # pragma: no cover
    jiwer = None


def is_tesseract_available() -> bool:
    """Return True if pytesseract is installed and the tesseract binary is reachable."""
    if pytesseract is None:
        return False
    if shutil.which("tesseract") is not None:
        return True
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _pillow_pdf_bytes(img_rgb: np.ndarray, dpi: float = 150.0) -> bytes:
    buf = io.BytesIO()
    pil_img = Image.fromarray(img_rgb.astype(np.uint8), mode="RGB")
    pil_img.save(buf, format="PDF", resolution=dpi)
    return buf.getvalue()


def evaluate_ocr_and_pdf(
    img_rgb: np.ndarray,
    lang: str = "ind+eng",
    use_sauvola: bool = False,
) -> dict[str, Any]:
    """Run OCR and generate PDF bytes (Searchable PDF if Tesseract is available)."""
    t0 = time.perf_counter()
    pil_img = Image.fromarray(img_rgb.astype(np.uint8), mode="RGB")
    tess_ok = is_tesseract_available()

    if tess_ok and pytesseract is not None:
        cfg = "--oem 1 --psm 6"
        if use_sauvola:
            cfg += " -c thresholding_method=2"
        try:
            text = pytesseract.image_to_string(pil_img, lang=lang, config=cfg)
            pdf_bytes = pytesseract.image_to_pdf_or_hocr(pil_img, extension="pdf", lang=lang, config=cfg)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "text": text.strip(),
                "pdf_bytes": bytes(pdf_bytes),
                "latency_ms": round(latency_ms, 2),
                "ocr_available": True,
                "searchable_pdf": True,
                "note": "Searchable PDF (Tesseract OCR)",
            }
        except Exception as exc:
            pdf_bytes = _pillow_pdf_bytes(img_rgb)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "text": "",
                "pdf_bytes": pdf_bytes,
                "latency_ms": round(latency_ms, 2),
                "ocr_available": False,
                "searchable_pdf": False,
                "note": f"Tesseract gagal dijalankan ({exc}); fallback ke PDF gambar.",
            }

    pdf_bytes = _pillow_pdf_bytes(img_rgb)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": "",
        "pdf_bytes": pdf_bytes,
        "latency_ms": round(latency_ms, 2),
        "ocr_available": False,
        "searchable_pdf": False,
        "note": "Tesseract/pytesseract belum terpasang; PDF diekspor sebagai citra RGB (pasang Tesseract 5 + ind/eng untuk Searchable PDF).",
    }


def normalize_ocr_text(text: str) -> str:
    """Normalize whitespace and line breaks deterministically for CER/WER comparison."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip().lower()


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer_wer(gt_text: str, pred_text: str, normalize: bool = True) -> dict[str, float]:
    """Compute Character Error Rate (CER) and Word Error Rate (WER)."""
    ref = normalize_ocr_text(gt_text) if normalize else gt_text
    hyp = normalize_ocr_text(pred_text) if normalize else pred_text

    if jiwer is not None:
        cer_val = float(jiwer.cer(ref, hyp)) if ref else (0.0 if not hyp else 1.0)
        wer_val = float(jiwer.wer(ref, hyp)) if ref else (0.0 if not hyp else 1.0)
        return {"cer": round(cer_val, 5), "wer": round(wer_val, 5)}

    cer_val = _levenshtein(ref, hyp) / max(len(ref), 1)
    ref_words = ref.split()
    hyp_words = hyp.split()
    wer_val = _levenshtein(ref_words, hyp_words) / max(len(ref_words), 1)
    return {"cer": round(float(cer_val), 5), "wer": round(float(wer_val), 5)}
