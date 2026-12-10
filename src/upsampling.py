"""Full-resolution post-processing upsampling strategies (no retraining required)."""

from __future__ import annotations

import cv2
import numpy as np


def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if img.dtype == np.uint8 or arr.max(initial=0.0) > 1.0 + 1e-5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def upsample_full_res(
    img_full_rgb: np.ndarray,
    img_512_rgb: np.ndarray,
    pred_512_rgb: np.ndarray,
    mode: str = "gain_lab",
    eps: float = 1e-3,
) -> np.ndarray:
    """Project shadow correction from 512x512 inference back to full camera resolution.

    Modes:
    - ``additive_rgb``: ``clip(x_full + bicubic_up(pred_512 - x_512), 0, 1)``
    - ``gain_rgb``: ``clip(x_full * bicubic_up(clip((pred_512 + eps)/(x_512 + eps), 0.5, 4.0)), 0, 1)``
    - ``gain_lab`` (recommended): multiplicative gain on CIELAB ``L`` (preserves crisp dark
      text contrast inside shadows) + smooth additive residual on chroma ``(a, b)``.
    """
    full_f = _to_float01(img_full_rgb)
    in512_f = _to_float01(img_512_rgb)
    pr512_f = _to_float01(pred_512_rgb)

    h_full, w_full = full_f.shape[:2]

    if mode == "additive_rgb":
        delta_512 = pr512_f - in512_f
        delta_full = cv2.resize(delta_512, (w_full, h_full), interpolation=cv2.INTER_CUBIC)
        out_f = np.clip(full_f + delta_full, 0.0, 1.0)
        return (out_f * 255.0).round().astype(np.uint8)

    if mode == "gain_rgb":
        gain_512 = np.clip((pr512_f + eps) / (in512_f + eps), 0.5, 4.0)
        gain_full = cv2.resize(gain_512, (w_full, h_full), interpolation=cv2.INTER_CUBIC)
        out_f = np.clip(full_f * gain_full, 0.0, 1.0)
        return (out_f * 255.0).round().astype(np.uint8)

    if mode == "gain_lab":
        # OpenCV float32 RGB->LAB expects RGB in [0, 1] and outputs L in [0, 100], a,b in [-127, 127].
        lab_full = cv2.cvtColor(full_f, cv2.COLOR_RGB2LAB)
        lab_in512 = cv2.cvtColor(in512_f, cv2.COLOR_RGB2LAB)
        lab_pr512 = cv2.cvtColor(pr512_f, cv2.COLOR_RGB2LAB)

        gain_l_512 = np.clip((lab_pr512[..., 0] + 1.0) / (lab_in512[..., 0] + 1.0), 0.5, 4.0)
        delta_ab_512 = lab_pr512[..., 1:] - lab_in512[..., 1:]

        gain_l_full = cv2.resize(gain_l_512, (w_full, h_full), interpolation=cv2.INTER_CUBIC)
        delta_ab_full = cv2.resize(delta_ab_512, (w_full, h_full), interpolation=cv2.INTER_CUBIC)

        lab_out = lab_full.copy()
        lab_out[..., 0] = np.clip(lab_full[..., 0] * gain_l_full, 0.0, 100.0)
        lab_out[..., 1:] = np.clip(lab_full[..., 1:] + delta_ab_full, -127.0, 127.0)

        out_f = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        return (out_f * 255.0).round().astype(np.uint8)

    raise ValueError(f"Unsupported upsample mode '{mode}'. Choose 'gain_lab', 'gain_rgb', or 'additive_rgb'.")
