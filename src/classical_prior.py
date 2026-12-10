"""Classical DIP (PCD) illumination prior, pseudo-shadow mask, and classical baseline.

Note for pre-trained ONNX parity:
If you already trained a 4-channel ONNX checkpoint using an earlier ``classical_prior.py``
on another machine, you may replace this module (or match its ``mode`` parameter) with
that exact file to guarantee bit-exact feature parity at inference time.
"""

from __future__ import annotations

import cv2
import numpy as np


def _odd_kernel(size: float, min_size: int = 3) -> int:
    k = max(min_size, int(round(size)))
    return k if k % 2 == 1 else k + 1


def _to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_rgb)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max(initial=0.0) <= 1.0 + 1e-5 else 1.0
        return np.clip(arr * scale, 0.0, 255.0).round().astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def compute_illumination_prior(
    img_rgb: np.ndarray,
    ref_size: int = 640,
    mode: str = "legacy_abs",
    bth_abs_thresh: float = 15.0,
    bth_rel_thresh: float = 0.20,
) -> np.ndarray:
    """Compute normalized classical illumination prior map ``Prior_PCD`` in ``[0, 1]``.

    Pipeline:
    1. Convert RGB -> CIELAB and extract luminance channel ``L`` (0..255 OpenCV scale).
    2. Morphological Closing + Black-Top-Hat to separate dark text strokes from paper background.
    3. Selective Median (replace text pixels with median-filtered neighbors) + Gaussian Smoothing -> ``bg_local``.
    4. Proportional morphological dilation (~80x80 @640px) + Gaussian Blur -> ``bg_bright``.
    5. ``Prior_PCD = clip(bg_local / bg_bright, 0, 1)``.
    """
    rgb_u8 = _to_uint8_rgb(img_rgb)
    orig_h, orig_w = rgb_u8.shape[:2]

    scale = min(1.0, float(ref_size) / float(max(orig_h, orig_w)))
    if scale < 1.0:
        work_rgb = cv2.resize(rgb_u8, (max(16, round(orig_w * scale)), max(16, round(orig_h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work_rgb = rgb_u8

    wh, ww = work_rgb.shape[:2]
    work_ref = float(max(wh, ww))

    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)
    l_u8 = lab[..., 0]
    l_f = l_u8.astype(np.float32)

    # 1. Text-vs-background separation via Morphological Closing + Black-Top-Hat
    k_text = _odd_kernel(work_ref * (15.0 / 640.0), min_size=5)
    se_text = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_text, k_text))
    l_closed = cv2.morphologyEx(l_u8, cv2.MORPH_CLOSE, se_text).astype(np.float32)
    bth = np.maximum(l_closed - l_f, 0.0)

    if mode == "relative":
        text_mask = (bth / (l_closed + 1.0)) > bth_rel_thresh
    elif mode == "legacy_abs":
        text_mask = bth > bth_abs_thresh
    else:
        raise ValueError(f"Unknown prior mode '{mode}'. Use 'legacy_abs' or 'relative'.")

    # 2. Selective Median + Gaussian Smoothing -> bg_local
    k_med = _odd_kernel(work_ref * (19.0 / 640.0), min_size=5)
    l_med = cv2.medianBlur(l_u8, k_med).astype(np.float32)
    bg_local = np.where(text_mask, l_med, l_f)
    # Second selective pass using local closing suppresses thick stroke remnants
    k_med2 = _odd_kernel(work_ref * (11.0 / 640.0), min_size=3)
    bg_local_med = cv2.medianBlur(np.clip(bg_local, 0, 255).astype(np.uint8), k_med2).astype(np.float32)
    bg_local = np.where(text_mask, bg_local_med, bg_local)

    sigma_local = max(2.0, work_ref * (5.0 / 640.0))
    bg_local = cv2.GaussianBlur(bg_local, (0, 0), sigmaX=sigma_local, sigmaY=sigma_local)

    # 3. Proportional Dilation (~80x80 @640px) + Gaussian Blur -> bg_bright
    k_bright = _odd_kernel(work_ref * (80.0 / 640.0), min_size=15)
    se_bright = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bright, k_bright))
    bg_bright = cv2.dilate(bg_local, se_bright)
    sigma_bright = max(6.0, work_ref * (21.0 / 640.0))
    bg_bright = cv2.GaussianBlur(bg_bright, (0, 0), sigmaX=sigma_bright, sigmaY=sigma_bright)

    prior_work = np.clip(bg_local / np.maximum(bg_bright, 1e-3), 0.0, 1.0).astype(np.float32)

    if (wh, ww) != (orig_h, orig_w):
        prior = cv2.resize(prior_work, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        prior = np.clip(prior, 0.0, 1.0).astype(np.float32)
    else:
        prior = prior_work
    return prior


def compute_pseudo_shadow_mask(
    inp_rgb: np.ndarray,
    tgt_rgb: np.ndarray,
    rel_thresh: float = 0.12,
    sigma: float = 5.0,
) -> np.ndarray:
    """Derive deterministic binary shadow mask (float32 0.0/1.0) from aligned input/target pair."""
    in_u8 = _to_uint8_rgb(inp_rgb)
    tg_u8 = _to_uint8_rgb(tgt_rgb)

    l_in = cv2.cvtColor(in_u8, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    l_tg = cv2.cvtColor(tg_u8, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)

    l_in_s = cv2.GaussianBlur(l_in, (0, 0), sigmaX=sigma, sigmaY=sigma)
    l_tg_s = cv2.GaussianBlur(l_tg, (0, 0), sigmaX=sigma, sigmaY=sigma)

    rel_drop = (l_tg_s - l_in_s) / np.maximum(l_tg_s, 10.0)
    mask_u8 = (rel_drop > rel_thresh).astype(np.uint8) * 255
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, se)
    return (mask_u8 > 127).astype(np.float32)


def classical_shadow_removal(
    img_rgb: np.ndarray,
    prior: np.ndarray | None = None,
    ref_size: int = 640,
    min_prior: float = 0.25,
) -> np.ndarray:
    """Pure classical PCD baseline: normalize CIELAB L channel by Prior_PCD ratio."""
    rgb_u8 = _to_uint8_rgb(img_rgb)
    if prior is None:
        prior = compute_illumination_prior(rgb_u8, ref_size=ref_size)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    denom = np.clip(prior, min_prior, 1.0)
    lab[..., 0] = np.clip(lab[..., 0] / denom, 0.0, 255.0)
    out_u8 = cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_u8


def prior_to_heatmap_rgb(prior: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] prior map into an RGB heatmap visualization for UI display."""
    p_u8 = np.clip(np.asarray(prior, dtype=np.float32) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    bgr = cv2.applyColorMap(p_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
