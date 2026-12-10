"""Auto-crop, four-point perspective correction, and synthetic perspective evaluation helpers.

Extracted and modularized from notebookfc318bd29a.ipynb (Anggota 1).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

CONF_EDGE_MEAN = 0.7
CONF_EDGE_MIN = 0.4
BORDER_SUPPORT = 0.3


def order_points(pts: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    ordered = np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)
    if len({tuple(p) for p in ordered}) < 4:
        c = pts.mean(0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        ordered = pts[np.argsort(ang)]
        start = int(np.argmin(ordered.sum(1)))
        ordered = np.roll(ordered, -start, axis=0)
    return ordered


def _quad_from_contour(cnt: np.ndarray) -> tuple[np.ndarray, str]:
    peri = cv2.arcLength(cnt, True)
    hull = cv2.convexHull(cnt)
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), "approxPolyDP"
    return cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32), "minAreaRect"


def _odd(n: int) -> int:
    return int(n) | 1


def _candidate_maps(small: np.ndarray, k: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    l_ch, s_ch = lab[..., 0], hsv[..., 1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    l_closed = cv2.GaussianBlur(cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, kernel, iterations=2), (5, 5), 0)
    s_open = cv2.GaussianBlur(cv2.morphologyEx(s_ch, cv2.MORPH_OPEN, kernel), (5, 5), 0)
    clean = lambda b: cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)

    canny_l = cv2.morphologyEx(
        cv2.dilate(cv2.Canny(l_closed, 30, 100), np.ones((3, 3), np.uint8), iterations=2),
        cv2.MORPH_CLOSE,
        kernel,
    )
    _, th_l = cv2.threshold(l_closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th_s = cv2.threshold(s_open, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th_l = clean(th_l)

    # Relative black-hat keeps text contrast visible even inside dark shadows.
    tk = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(max(3, k // 2)), _odd(max(3, k // 2))))
    cl = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, tk).astype(np.float32)
    text = (((cl - l_ch) / (cl + 1.0)) > 0.25).astype(np.uint8) * 255
    text = cv2.morphologyEx(text, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(2 * k), _odd(2 * k))))
    text = cv2.morphologyEx(text, cv2.MORPH_OPEN, kernel)
    union = cv2.morphologyEx(cv2.bitwise_or(th_l, text), cv2.MORPH_CLOSE, kernel)

    edges = np.zeros(l_ch.shape, np.uint8)
    for ch, (lo, hi) in ((lab[..., 0], (20, 60)), (lab[..., 1], (8, 24)), (lab[..., 2], (8, 24))):
        edges |= cv2.Canny(cv2.GaussianBlur(cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel), (5, 5), 0), lo, hi)
    region_maps = {"canny_L": canny_l, "otsu_L": th_l, "otsu_S": clean(th_s), "union": union}
    return region_maps, edges


def _on_border(a: np.ndarray, b: np.ndarray, w: int, h: int, tol: int = 3) -> bool:
    return any(
        (a[i] <= tol and b[i] <= tol) or (a[i] >= lim - 1 - tol and b[i] >= lim - 1 - tol)
        for i, lim in ((0, w), (1, h))
    )


def _edge_support(quad: np.ndarray, edge_dil: np.ndarray, n: int = 60) -> tuple[float, float]:
    h, w = edge_dil.shape
    sup = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        if _on_border(a, b, w, h):
            sup.append(BORDER_SUPPORT)
            continue
        t = np.linspace(0.05, 0.95, n)[:, None]
        p = (a + (b - a) * t).round().astype(int)
        p[:, 0] = p[:, 0].clip(0, w - 1)
        p[:, 1] = p[:, 1].clip(0, h - 1)
        sup.append(float((edge_dil[p[:, 1], p[:, 0]] > 0).mean()))
    return float(np.mean(sup)), float(np.min(sup))


def _line_intersection(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> tuple[float, float] | None:
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-6:
        return None
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return ((a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d)


def _hough_quads(edges: np.ndarray, keep: int = 6) -> list[np.ndarray]:
    h, w = edges.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=int(0.2 * min(h, w)), maxLineGap=25)
    if lines is None:
        return []
    hor, ver = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        length = float(np.hypot(x2 - x1, y2 - y1))
        if (ang < 35 or ang > 145) and abs(x2 - x1) > 1e-6:
            pos = y1 + (y2 - y1) * (w / 2 - x1) / (x2 - x1)
            hor.append((pos, length, (x1, y1, x2, y2)))
        elif 55 < ang < 125 and abs(y2 - y1) > 1e-6:
            pos = x1 + (x2 - x1) * (h / 2 - y1) / (y2 - y1)
            ver.append((pos, length, (x1, y1, x2, y2)))

    def dedup(ls: list[tuple[float, float, tuple[float, float, float, float]]]) -> list[tuple[float, float, tuple[float, float, float, float]]]:
        out = []
        for p, ln, l in sorted(ls, key=lambda t: -t[1]):
            if all(abs(p - q) > 0.03 * max(h, w) for q, _, _ in out):
                out.append((p, ln, l))
        return out[:keep]

    hor = dedup(hor) + [(0.0, 0.0, (0.0, 0.0, float(w - 1), 0.0)), (float(h - 1), 0.0, (0.0, float(h - 1), float(w - 1), float(h - 1)))]
    ver = dedup(ver) + [(0.0, 0.0, (0.0, 0.0, 0.0, float(h - 1))), (float(w - 1), 0.0, (float(w - 1), 0.0, float(w - 1), float(h - 1)))]
    quads = []
    for i in range(len(hor)):
        for j in range(i + 1, len(hor)):
            top, bot = sorted([hor[i], hor[j]], key=lambda z: z[0])
            for m in range(len(ver)):
                for n in range(m + 1, len(ver)):
                    lef, rig = sorted([ver[m], ver[n]], key=lambda z: z[0])
                    pts = [
                        _line_intersection(top[2], lef[2]),
                        _line_intersection(top[2], rig[2]),
                        _line_intersection(bot[2], rig[2]),
                        _line_intersection(bot[2], lef[2]),
                    ]
                    if any(p is None for p in pts):
                        continue
                    q = np.array(pts, np.float32)
                    if (
                        (q[:, 0] < -0.02 * w).any()
                        or (q[:, 0] > 1.02 * w).any()
                        or (q[:, 1] < -0.02 * h).any()
                        or (q[:, 1] > 1.02 * h).any()
                    ):
                        continue
                    quads.append(q)
    return quads


def detect_document(
    img_rgb: np.ndarray,
    work_size: int = 800,
    min_area_ratio: float = 0.2,
    return_debug: bool = False,
) -> tuple[np.ndarray, dict]:
    """Detect 4 document corner coordinates (TL, TR, BR, BL) and confidence metadata."""
    h_orig, w_orig = img_rgb.shape[:2]
    scale = min(1.0, work_size / max(h_orig, w_orig))
    small = (
        cv2.resize(img_rgb, (round(w_orig * scale), round(h_orig * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else img_rgb
    )
    h, w = small.shape[:2]
    k = max(5, _odd(max(h, w) // 40))
    region_maps, edges = _candidate_maps(small, k)
    edge_dil = cv2.dilate(edges, np.ones((5, 5), np.uint8))

    cands = []
    for name, bmap in region_maps.items():
        cnts, _ = cv2.findContours(bmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            quad, how = _quad_from_contour(c)
            fill = cv2.contourArea(c) / max(cv2.contourArea(quad), 1.0)
            cands.append((quad, f"{name}+{how}", min(fill, 1.0 / max(fill, 1e-6)) * (1.0 if how == "approxPolyDP" else 0.8)))
    cands += [(q, "hough_lines", 1.0) for q in _hough_quads(edges)]

    best = None
    for quad, method, shape_f in cands:
        quad = order_points(quad)
        area_ratio = cv2.contourArea(quad) / float(h * w)
        if not (min_area_ratio <= area_ratio <= 0.995) or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        es_mean, es_min = _edge_support(quad, edge_dil)
        score = es_mean * np.sqrt(es_min) * shape_f * (area_ratio ** 0.25)
        if best is None or score > best["score"]:
            best = {
                "score": float(score),
                "quad": quad,
                "method": method,
                "area_ratio": float(area_ratio),
                "edge_mean": es_mean,
                "edge_min": es_min,
            }

    if best is None:
        corners = np.array([[0, 0], [w_orig - 1, 0], [w_orig - 1, h_orig - 1], [0, h_orig - 1]], np.float32)
        info: dict = {
            "found": False,
            "method": "full-image",
            "score": 0.0,
            "area_ratio": 1.0,
            "edge_mean": 0.0,
            "edge_min": 0.0,
        }
    else:
        corners = order_points(best["quad"] / scale)
        corners[:, 0] = np.clip(corners[:, 0], 0, w_orig - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, h_orig - 1)
        info = {
            "found": True,
            "method": best["method"],
            "area_ratio": round(best["area_ratio"], 3),
            **{key: round(best[key], 3) for key in ("score", "edge_mean", "edge_min")},
        }
    info["confident"] = bool(info["found"] and info["edge_mean"] >= CONF_EDGE_MEAN and info["edge_min"] >= CONF_EDGE_MIN)
    if return_debug:
        info["debug_maps"] = {**region_maps, "edges(L,a,b)": edges}
    return corners, info


def draw_quad(
    img_rgb: np.ndarray,
    corners: np.ndarray,
    color: tuple[int, int, int] = (255, 0, 0),
    thickness: int | None = None,
    dim_outside: bool = False,
    labels: bool = True,
) -> np.ndarray:
    """Draw detected quadrilateral overlay on an RGB image."""
    poly = corners.astype(np.int32).reshape(-1, 1, 2)
    out = img_rgb.copy()
    if dim_outside:
        inside = np.zeros(out.shape[:2], np.uint8)
        cv2.fillPoly(inside, [poly], 1)
        out[inside == 0] = (out[inside == 0] * 0.35).astype(np.uint8)
    t = thickness or max(3, max(img_rgb.shape[:2]) // 150)
    cv2.polylines(out, [poly], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners.astype(int)):
        cv2.circle(out, (x, y), t * 3, color, -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), t * 3, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
        if labels:
            org = (int(np.clip(x + t * 4, 0, out.shape[1] - t * 20)), int(np.clip(y - t * 4, t * 8, out.shape[0] - 1)))
            name = "TL TR BR BL".split()[i]
            cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, (255, 255, 255), t * 2, cv2.LINE_AA)
            cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, color, t, cv2.LINE_AA)
    return out


def four_point_transform(
    img: np.ndarray,
    corners: Sequence[Sequence[float]] | np.ndarray,
    out_size: tuple[int, int] | None = None,
    interp: int = cv2.INTER_CUBIC,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp quadrilateral region into a rectified top-down view."""
    tl, tr, br, bl = order_points(corners)
    if out_size is None:
        w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
        h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    else:
        w, h = out_size
    if w < 10 or h < 10:
        raise ValueError(f"Kuadrilateral terlalu kecil/degeneratif: {w}x{h}")
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    homography = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    warped = cv2.warpPerspective(img, homography, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    return warped, homography


def validate_manual_points(pts: Sequence[Sequence[float]] | np.ndarray, img_shape: tuple[int, ...]) -> np.ndarray:
    """Validate 4 manual corner points within image bounds and forming a convex quad."""
    pts_arr = np.asarray(pts, dtype=np.float32)
    if pts_arr.shape != (4, 2):
        raise ValueError(f"Butuh tepat 4 titik (x, y), diterima bentuk {pts_arr.shape}")
    h, w = img_shape[:2]
    if (pts_arr[:, 0] < 0).any() or (pts_arr[:, 0] > w - 1).any() or (pts_arr[:, 1] < 0).any() or (pts_arr[:, 1] > h - 1).any():
        raise ValueError(f"Ada titik di luar citra {w}x{h}: {pts_arr.tolist()}")
    q = order_points(pts_arr)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)) or cv2.contourArea(q) < 0.01 * h * w:
        raise ValueError("4 titik harus membentuk segi-empat cembung dengan luas >= 1% citra")
    return q


def scan_document(
    img_rgb: np.ndarray,
    auto_crop: bool = True,
    manual_pts: list[tuple[float, float]] | Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Primary auto-crop & perspective correction contract matching README.md."""
    warped, _, info = scan_document_with_extras(img_rgb, extra_images=(), auto_crop=auto_crop, manual_pts=manual_pts)
    return warped, info


def scan_document_with_extras(
    img_rgb: np.ndarray,
    extra_images: Iterable[np.ndarray] = (),
    auto_crop: bool = True,
    manual_pts: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Apply document crop/warp and optionally transform paired images (mask/target) identically."""
    info: dict = {"mode": "none", "confident": True, "corners": None}
    if manual_pts is not None:
        corners = validate_manual_points(manual_pts, img_rgb.shape)
        info["mode"] = "manual"
    elif auto_crop:
        corners, det = detect_document(img_rgb)
        info.update(det, mode="auto")
    else:
        return img_rgb, list(extra_images), info

    warped, homography = four_point_transform(img_rgb, corners)
    extras = [
        cv2.warpPerspective(
            x,
            homography,
            warped.shape[1::-1],
            flags=cv2.INTER_NEAREST if x.ndim == 2 else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for x in extra_images
    ]
    info.update(
        corners=order_points(corners).round(1).tolist(),
        homography=homography.round(5).tolist(),
        out_size=warped.shape[1::-1],
    )
    return warped, extras, info


def make_background(h: int, w: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Generate synthetic textured table background ('wood', 'fabric', or 'gray')."""
    if kind == "wood":
        y = np.arange(h, dtype=np.float32)[:, None]
        x = np.arange(w, dtype=np.float32)[None, :]
        grain = np.sin((y + 15.0 * np.sin(x / 60.0)) / rng.uniform(4.0, 9.0)) * 18.0
        bg = np.float32([120, 80, 45]) + grain[..., None] * np.float32([1.0, 0.8, 0.5])
    elif kind == "fabric":
        bg = np.full((h, w, 3), rng.uniform(40, 110, 3), np.float32)
    else:
        bg = np.full((h, w, 3), rng.uniform(70, 150), np.float32)
    bg += rng.normal(0, 8, (h, w, 3))
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2)
    vy = ((np.arange(h, dtype=np.float32) - h / 2.0) / h) ** 2
    vx = ((np.arange(w, dtype=np.float32) - w / 2.0) / w) ** 2
    vig = 1.0 - 0.35 * (vy[:, None] + vx[None, :])
    return np.clip(bg * vig[..., None], 0, 255).astype(np.uint8)


def make_synthetic_photo(
    doc_rgb: np.ndarray,
    rng: np.random.Generator,
    out_long: int = 1200,
    bg_kind: str = "wood",
    max_jitter: float = 0.12,
    extra_doc_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp a flat document (and optional paired target) onto a synthetic table background."""
    dh, dw = doc_rgb.shape[:2]
    s = (out_long * 0.75) / max(dh, dw)
    doc = cv2.resize(doc_rgb, (round(dw * s), round(dh * s)), interpolation=cv2.INTER_AREA)
    dh, dw = doc.shape[:2]
    h_canv, w_canv = (out_long, int(out_long * 0.8)) if dh >= dw else (int(out_long * 0.8), out_long)
    ox, oy = (w_canv - dw) / 2.0, (h_canv - dh) / 2.0
    j = lambda: float(rng.uniform(-max_jitter, max_jitter))
    dst = np.array(
        [
            [ox + j() * dw, oy + j() * dh],
            [ox + dw + j() * dw, oy + j() * dh],
            [ox + dw + j() * dw, oy + dh + j() * dh],
            [ox + j() * dw, oy + dh + j() * dh],
        ],
        np.float32,
    )
    dst[:, 0] = np.clip(dst[:, 0], 5, w_canv - 6)
    dst[:, 1] = np.clip(dst[:, 1], 5, h_canv - 6)
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(doc, m, (w_canv, h_canv))
    alpha = cv2.warpPerspective(np.full((dh, dw), 255, np.uint8), m, (w_canv, h_canv))
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0).astype(np.float32) / 255.0
    bg = make_background(h_canv, w_canv, bg_kind, rng)
    photo = cv2.blendLinear(warped, bg, alpha, 1.0 - alpha)
    if extra_doc_rgb is None:
        return photo, dst
    extra = cv2.resize(extra_doc_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
    warped_extra = cv2.warpPerspective(extra, m, (w_canv, h_canv))
    photo_extra = cv2.blendLinear(warped_extra, bg, alpha, 1.0 - alpha)
    return photo, photo_extra, dst


def quad_iou(q1: np.ndarray, q2: np.ndarray, shape: tuple[int, ...]) -> float:
    """Compute polygon IoU between two 4-point quadrilaterals."""
    m1 = np.zeros(shape[:2], np.uint8)
    m2 = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m1, [q1.astype(np.int32)], 1)
    cv2.fillPoly(m2, [q2.astype(np.int32)], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter / max(union, 1))
