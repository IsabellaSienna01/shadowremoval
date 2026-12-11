"""Core modules for Document Shadow Removal (Kelompok 2 - PCVK)."""

from .auto_crop import detect_document, draw_quad, four_point_transform, order_points, scan_document, validate_manual_points
from .classical_prior import (
    apply_synthetic_shadow,
    classical_shadow_removal,
    compute_illumination_prior,
    compute_pseudo_shadow_mask,
    generate_synthetic_shadow_mask,
    prior_to_heatmap_rgb,
    remove_shadow_classical_rgb,
)
from .inference import ShadowRemovalONNX
from .ocr_pdf import compute_cer_wer, evaluate_ocr_and_pdf, is_tesseract_available, normalize_ocr_text
from .upsampling import upsample_full_res

__all__ = [
    "ShadowRemovalONNX",
    "apply_synthetic_shadow",
    "classical_shadow_removal",
    "compute_cer_wer",
    "compute_illumination_prior",
    "compute_pseudo_shadow_mask",
    "detect_document",
    "draw_quad",
    "evaluate_ocr_and_pdf",
    "four_point_transform",
    "generate_synthetic_shadow_mask",
    "is_tesseract_available",
    "normalize_ocr_text",
    "order_points",
    "prior_to_heatmap_rgb",
    "remove_shadow_classical_rgb",
    "scan_document",
    "upsample_full_res",
    "validate_manual_points",
]
