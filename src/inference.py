"""ONNX Runtime inference wrapper with graceful Classical PCD fallback."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classical_prior import classical_shadow_removal, compute_illumination_prior, prior_to_heatmap_rgb
from .upsampling import upsample_full_res

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "weights" / "hybrid_4ch.onnx"


class ShadowRemovalONNX:
    """Runs 512x512 ONNX shadow removal and full-resolution residual/gain upsampling."""

    def __init__(
        self,
        onnx_path: str | os.PathLike | None = None,
        work_size: int = 512,
        prior_mode: str = "legacy_abs",
    ):
        self.work_size = int(work_size)
        self.prior_mode = prior_mode
        self.onnx_path = Path(onnx_path) if onnx_path is not None else DEFAULT_ONNX_PATH
        self.session: Any = None
        self.input_name: str = "input"
        self.in_channels: int = 4
        self.is_onnx_loaded: bool = False
        self.backend: str = "classical_fallback"

        if self.onnx_path.is_file():
            self._load_session(self.onnx_path)

    def _load_session(self, path: Path) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        inp_meta = self.session.get_inputs()[0]
        self.input_name = inp_meta.name
        shape = inp_meta.shape
        if len(shape) >= 2 and isinstance(shape[1], int):
            self.in_channels = int(shape[1])
        self.is_onnx_loaded = True
        active_provider = self.session.get_providers()[0]
        self.backend = f"onnx:{active_provider} ({self.in_channels}ch)"

    def predict_512(self, img_rgb_512: np.ndarray, prior_512: np.ndarray) -> np.ndarray:
        """Run 512x512 inference returning float32 RGB in [0, 1]."""
        img_f = img_rgb_512.astype(np.float32)
        if img_rgb_512.dtype == np.uint8 or img_f.max(initial=0.0) > 1.0 + 1e-5:
            img_f = img_f / 255.0
        img_f = np.clip(img_f, 0.0, 1.0)

        if not self.is_onnx_loaded or self.session is None:
            out_u8 = classical_shadow_removal((img_f * 255.0).round().astype(np.uint8), prior=prior_512)
            return out_u8.astype(np.float32) / 255.0

        if self.in_channels == 4:
            p = np.clip(prior_512.astype(np.float32), 0.0, 1.0)[..., None]
            inp_hwc = np.concatenate([img_f, p], axis=2)
        else:
            inp_hwc = img_f

        inp_nchw = inp_hwc.transpose(2, 0, 1)[None, ...].astype(np.float32)
        pred_nchw = self.session.run(None, {self.input_name: inp_nchw})[0]
        pred_hwc = np.clip(pred_nchw[0].transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)
        return pred_hwc

    def process_full_image(self, img_rgb: np.ndarray, upsample_mode: str = "gain_lab") -> dict[str, Any]:
        """Execute Stage 2 (Prior PCD) -> Stage 3 (512px Model) -> Stage 4 (Full-Res Upsampling)."""
        t0 = time.perf_counter()
        prior_full = compute_illumination_prior(img_rgb, ref_size=640, mode=self.prior_mode)
        t_prior = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ws = self.work_size
        img_512 = cv2.resize(img_rgb, (ws, ws), interpolation=cv2.INTER_AREA)
        prior_512 = cv2.resize(prior_full, (ws, ws), interpolation=cv2.INTER_AREA)
        pred_512 = self.predict_512(img_512, prior_512)
        t_infer = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        out_full = upsample_full_res(img_rgb, img_512, pred_512, mode=upsample_mode)
        t_up = (time.perf_counter() - t2) * 1000.0

        return {
            "output_rgb": out_full,
            "prior_map": prior_full,
            "prior_vis_rgb": prior_to_heatmap_rgb(prior_full),
            "pred_512_rgb": (pred_512 * 255.0).round().astype(np.uint8),
            "timings_ms": {
                "prior_pcd": round(t_prior, 2),
                "inference": round(t_infer, 2),
                "upsampling": round(t_up, 2),
            },
            "backend": self.backend,
            "is_onnx_loaded": self.is_onnx_loaded,
        }
