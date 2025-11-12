#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_coin.py — Robust coin extractor with camera exposure calibration.

- Avoid blown-out (white) coins from webcams by letting AE settle, then calibrating exposure if needed.
- Supports file input, auto-naming, backend fallbacks, sharpness selection, and strong circle detection.

Examples
  python extract_coin.py --camera
  python extract_coin.py --camera --backend auto --frames 5 --warmup 10
  python extract_coin.py --camera --exposure-mode calibrate --max-highlights 0.01 --target-mean 120
  python extract_coin.py input.jpg out.png
  python extract_coin.py --list-cameras
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ------------------------------ Utilities ---------------------------------- #

def _fail(msg: str, code: int = 2) -> None:
    sys.stderr.write(str(msg).rstrip() + "\n")
    sys.exit(code)


def _auto_filename(prefix: str = "coin", ext: str = ".png") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"{prefix}_{ts}{ext}")


def _read_color_image(p: Path) -> np.ndarray:
    if not p.is_file():
        _fail(f"Error: file not found — {p}")
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        _fail(f"Error: unable to read image — {p}")
    return img


def _variance_of_laplacian(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_stats(img_bgr: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean, highlight_ratio, shadow_ratio) on 8-bit gray."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    hi = float(np.mean(gray >= 250))  # near-white
    lo = float(np.mean(gray <= 5))    # near-black
    return mean, hi, lo


def _backend_codes(preference: str) -> List[int]:
    CAP = lambda name, default=None: getattr(cv2, name, default)
    any_code = CAP("CAP_ANY", 0)
    order_all = [
        any_code,
        CAP("CAP_MSMF", None),
        CAP("CAP_DSHOW", None),
        CAP("CAP_AVFOUNDATION", None),
        CAP("CAP_V4L2", None),
        CAP("CAP_GSTREAMER", None),
    ]
    pref = preference.strip().lower()
    named = {
        "auto": [any_code],
        "any": [any_code],
        "msmf": [CAP("CAP_MSMF", None)],
        "dshow": [CAP("CAP_DSHOW", None)],
        "avf": [CAP("CAP_AVFOUNDATION", None)],
        "v4l2": [CAP("CAP_V4L2", None)],
        "gstreamer": [CAP("CAP_GSTREAMER", None)],
        "all": order_all,
    }.get(pref, [any_code])

    out: List[int] = []
    seen = set()
    for c in named if pref != "auto" else order_all:
        if c is None or c in seen:
            continue
        out.append(c)
        seen.add(c)
    return out or [any_code]


def _set_if_supported(cap: cv2.VideoCapture, prop_name: str, value: float) -> bool:
    if not hasattr(cv2, prop_name):
        return False
    prop = getattr(cv2, prop_name)
    try:
        ok = cap.set(prop, float(value))
        rd = cap.get(prop)
        return bool(ok) and (not np.isnan(rd))
    except Exception:
        return False


def _try_set_autoexposure(cap: cv2.VideoCapture, enable: Optional[bool]) -> None:
    if enable is None or not hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
        return
    prop = cv2.CAP_PROP_AUTO_EXPOSURE
    # Different backends use different scales; try a few typical values.
    for v in ([1.0, 0.25] if enable else [0.0, 0.75]):
        try:
            cap.set(prop, v)
            _ = cap.get(prop)
        except Exception:
            continue


def _try_set_autofocus(cap: cv2.VideoCapture, enable: Optional[bool]) -> None:
    if enable is None or not hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
        return
    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if enable else 0.0)
        _ = cap.get(cv2.CAP_PROP_AUTOFOCUS)
    except Exception:
        return


# ----------------------- Exposure Calibration Logic ------------------------- #

def _is_overexposed(mean: float, hi_ratio: float, target_mean: float, max_hi: float) -> bool:
    return (hi_ratio > max_hi) or (mean > max(150.0, target_mean + 25.0))


def _exposure_candidates() -> List[float]:
    """
    A mixed bag that tends to work across MSMF/DSHOW (negative log2-ish)
    and V4L2 (often positive time units). We'll try several and evaluate.
    """
    return [
        # Likely 'shorter' exposures first to reduce blowout
        -12, -10, -9, -8, -7, -6, -5, -4, -3, -2,
        2, 3, 5, 7, 10, 15, 20, 25, 33, 40, 50
    ]


def _gain_candidates() -> List[float]:
    # Conservative gain options (lower first)
    return [0, 1, 2, 4, 8, 16]


def _calibrate_exposure(
    cap: cv2.VideoCapture,
    warmup_frames: int,
    target_mean: float,
    max_highlights: float,
    calib_tries: int,
    calib_warmup: int,
    timeout_s: float,
) -> Tuple[np.ndarray, str]:
    """
    Let AE settle, evaluate. If still overexposed, disable AE and scan exposure/gain
    candidates to pick the least-clipped frame near target brightness.

    Returns: (frame_bgr, note_string)
    """
    t_start = time.time()
    # 1) Ensure AUTO exposure on, let it settle
    _try_set_autoexposure(cap, True)
    for _ in range(max(0, warmup_frames)):
        if time.time() - t_start > timeout_s:
            break
        cap.read()
    ok, frame = cap.read()
    if ok and frame is not None:
        mean, hi, _ = _frame_stats(frame)
        if not _is_overexposed(mean, hi, target_mean, max_highlights):
            return frame, "AE-OK"

    # 2) Still too bright: try manual sweep
    _try_set_autoexposure(cap, False)

    best_frame = None
    best_loss = float("inf")
    best_note = "manual-scan"
    tried = 0

    for exp_val in _exposure_candidates():
        if tried >= calib_tries or (time.time() - t_start) > timeout_s:
            break
        tried += 1
        _set_if_supported(cap, "CAP_PROP_EXPOSURE", exp_val)

        for g in _gain_candidates():
            if (time.time() - t_start) > timeout_s:
                break
            _set_if_supported(cap, "CAP_PROP_GAIN", g)

            # short settle per candidate
            for _ in range(max(0, calib_warmup)):
                cap.read()

            ok, fr = cap.read()
            if not ok or fr is None:
                continue

            mean, hi, lo = _frame_stats(fr)
            # Loss: heavy penalty for highlights, then distance from target mean
            loss = (max(0.0, hi - max_highlights) * 50.0) + (abs(mean - target_mean) / 255.0)
            # Tiny tie-breaker toward sharper frames
            loss -= min(_variance_of_laplacian(fr) / 1e6, 0.05)

            if loss < best_loss:
                best_loss = loss
                best_frame = fr.copy()
                best_note = f"EXP={exp_val},GAIN={g},mean={mean:.1f},hi={hi:.3f}"

            # Early stop if great
            if hi <= max_highlights and 80.0 <= mean <= 160.0:
                return fr, best_note

    if best_frame is not None:
        return best_frame, best_note

    # 3) Fallback: last known frame (even if overexposed)
    if ok and frame is not None:
        return frame, "fallback-AE"
    _fail("Error: exposure calibration failed to capture a usable frame.")
    raise RuntimeError("unreachable")


# ----------------------------- Detection Core ------------------------------- #

def _enhance_gray(gray: np.ndarray) -> np.ndarray:
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    den = cv2.medianBlur(eq, 5)
    blur = cv2.GaussianBlur(den, (0, 0), 1.5)
    sharp = cv2.addWeighted(den, 1.4, blur, -0.4, 0)
    return sharp


def _auto_canny_thresholds(gray: np.ndarray) -> Tuple[int, int]:
    med = float(np.median(gray))
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * med))
    upper = int(min(255, (1.0 + sigma) * med))
    if upper <= lower:
        lower, upper = 50, 150
    return lower, upper


def _gradient_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _auto_radius_range(h: int, w: int, user_min: Optional[int], user_max: Optional[int]) -> Tuple[int, int]:
    base_min = int(max(12, round(0.08 * min(h, w))))
    base_max = int(max(base_min + 5, round(0.48 * min(h, w))))
    rmin = int(user_min) if user_min is not None else base_min
    rmax = int(user_max) if user_max is not None else base_max
    if rmin < 5 or rmax < 5:
        _fail("Error: radius bounds must be >= 5 pixels.")
    if rmin >= rmax:
        _fail(f"Error: min-radius ({rmin}) must be smaller than max-radius ({rmax}).")
    return rmin, rmax


def _annulus_mask(shape: Tuple[int, int], cx: float, cy: float, r: float, thick: int) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), max(0, int(round(r + thick))), 255, -1)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), max(0, int(round(r - thick))), 0, -1)
    return mask


def _ring_score(grad_mag: np.ndarray, cx: float, cy: float, r: float) -> float:
    thick = max(2, int(round(max(2.0, r * 0.03))))
    ring = _annulus_mask(grad_mag.shape, cx, cy, r, thick)
    vals = grad_mag[ring > 0]
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals)) / max(1.0, np.sqrt(r))


def _detect_by_hough(gray: np.ndarray, rmin: int, rmax: int) -> List[Tuple[float, float, float]]:
    _, hi = _auto_canny_thresholds(gray)
    tries = [
        (1.2, 60), (1.2, 50), (1.2, 40), (1.2, 35), (1.2, 30), (1.2, 25),
        (1.0, 50), (1.0, 40), (1.0, 30)
    ]
    min_dist = max(10, min(gray.shape) // 8)
    out: List[Tuple[float, float, float]] = []
    for dp, p2 in tries:
        cir = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
            param1=int(hi), param2=int(p2),
            minRadius=int(rmin), maxRadius=int(rmax)
        )
        if cir is not None:
            out.extend([(float(x), float(y), float(r)) for (x, y, r) in cir[0]])
    return out


def _detect_by_contours(gray: np.ndarray, rmin: int, rmax: int) -> List[Tuple[float, float, float]]:
    lo, hi = _auto_canny_thresholds(gray)
    edges = cv2.Canny(gray, lo, hi)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ker, iterations=1)
    cnts_info = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnts_info[0] if len(cnts_info) == 2 else cnts_info[1]
    cands: List[Tuple[float, float, float]] = []
    area_min = np.pi * (rmin ** 2) * 0.25
    area_max = np.pi * (rmax ** 2) * 1.25
    for cnt in contours:
        if len(cnt) < 5:
            continue
        area = float(cv2.contourArea(cnt))
        if area < area_min or area > area_max:
            continue
        per = float(cv2.arcLength(cnt, True))
        if per <= 0.0:
            continue
        circularity = 4.0 * np.pi * area / (per * per + 1e-6)
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if not (rmin <= r <= rmax):
            continue
        if circularity >= 0.62:
            cands.append((float(cx), float(cy), float(r)))
    return cands


def _pick_best_circle(gray: np.ndarray, candidates: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    if not candidates:
        _fail("Error: no circular candidates found (Hough and contour fallback both failed).")
    grad = _gradient_mag(gray)
    h, w = gray.shape
    best = None
    best_score = -1.0
    for (x, y, r) in candidates:
        score = _ring_score(grad, x, y, r)
        margin = min(x, y, w - x, h - y) - r
        if margin < 0:
            score *= max(0.25, 1.0 + margin / max(1.0, r))
        if score > best_score:
            best_score = score
            best = (x, y, r)
    assert best is not None
    return best


def _safe_crop_bounds(h: int, w: int, cx: float, cy: float, r: float, pad_frac: float) -> Tuple[int, int, int, int]:
    pad_px = max(0, int(round(pad_frac * r)))
    x1 = max(0, int(round(cx - r - pad_px)))
    y1 = max(0, int(round(cy - r - pad_px)))
    x2 = min(w, int(round(cx + r + pad_px)))
    y2 = min(h, int(round(cy + r + pad_px)))
    if x2 <= x1 or y2 <= y1:
        _fail("Error: computed crop bounds are invalid.")
    return x1, y1, x2, y2


def _gaussian_feather(mask: np.ndarray, sigma_px: int) -> np.ndarray:
    if sigma_px <= 0:
        return (mask > 0).astype(np.uint8) * 255
    k = int(max(3, (sigma_px * 4) | 1))
    blurred = cv2.GaussianBlur(mask, (k, k), sigma_px)
    norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


# ----------------------------- Main Steps ----------------------------------- #

def extract_coin_from_bgr(
    bgr: np.ndarray,
    out_path: Path,
    min_radius: Optional[int],
    max_radius: Optional[int],
    pad: float,
    feather_px: int,
    debug_dir: Optional[Path],
) -> None:
    if out_path.suffix.lower() != ".png":
        _fail("Error: output must be a .png to preserve transparency.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h0, w0 = bgr.shape[:2]
    if h0 < 50 or w0 < 50:
        _fail("Error: image too small for circle detection (<50 px in a dimension).")

    gray0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray0 = _enhance_gray(gray0)

    max_side = max(h0, w0)
    DETECT_MAX = 1600
    scale = 1.0 if max_side <= DETECT_MAX else (DETECT_MAX / float(max_side))
    gray = cv2.resize(gray0, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray0
    hs, ws = gray.shape[:2]

    rmin, rmax = _auto_radius_range(hs, ws, min_radius, max_radius)

    cands = _detect_by_hough(gray, rmin, rmax)
    cands += _detect_by_contours(gray, rmin, rmax)
    x_s, y_s, r_s = _pick_best_circle(gray, cands)

    x = x_s / scale
    y = y_s / scale
    r = r_s / scale

    full_mask = np.zeros((h0, w0), np.uint8)
    cv2.circle(full_mask, (int(round(x)), int(round(y))), int(round(r)), 255, -1)

    x1, y1, x2, y2 = _safe_crop_bounds(h0, w0, x, y, r, pad_frac=float(pad))
    alpha_full = _gaussian_feather(full_mask, int(max(0, round(feather_px))))
    crop_alpha = alpha_full[y1:y2, x1:x2]
    crop_bgr = bgr[y1:y2, x1:x2].copy()
    bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = crop_alpha

    ok = cv2.imwrite(str(out_path), bgra)
    if not ok:
        _fail(f"Error: failed to write output — {out_path}")

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        overlay = bgr.copy()
        cv2.circle(overlay, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 2)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.imwrite(str(dbg / "01_enhanced_gray.png"), gray0)
        cv2.imwrite(str(dbg / "02_detection_scale_gray.png"), gray)
        cv2.imwrite(str(dbg / "03_overlay_detection.png"), overlay)
        cv2.imwrite(str(dbg / "04_alpha_preview.png"), crop_alpha)


def _capture_single_frame(
    cam_index: int,
    backend_pref: str,
    width: Optional[int],
    height: Optional[int],
    fps: Optional[float],
    warmup: int,
    frames: int,
    timeout_s: float,
    autofocus: Optional[bool],
    # Exposure control
    exposure_mode: str,
    exposure_value: Optional[float],
    target_mean: float,
    max_highlights: float,
    calib_tries: int,
    calib_warmup: int,
) -> Tuple[np.ndarray, str, Tuple[int, int, float]]:
    """
    Open camera with backend fallbacks, try auto exposure settle, then calibrate if needed.
    Returns (frame, backend_name, (W,H,FPS)).
    """
    backends = _backend_codes(backend_pref)
    last_err = "no backend attempted"

    for code in backends:
        backend_name = {
            getattr(cv2, "CAP_ANY", 0): "ANY",
            getattr(cv2, "CAP_MSMF", -1): "MSMF",
            getattr(cv2, "CAP_DSHOW", -2): "DSHOW",
            getattr(cv2, "CAP_AVFOUNDATION", -3): "AVF",
            getattr(cv2, "CAP_V4L2", -4): "V4L2",
            getattr(cv2, "CAP_GSTREAMER", -5): "GSTREAMER",
        }.get(code, f"backend_{int(code)}")

        try:
            cap = cv2.VideoCapture(cam_index, code)
        except Exception as e:
            last_err = f"{backend_name}: open exception: {e}"
            continue
        if not cap.isOpened():
            last_err = f"{backend_name}: cannot open camera index {cam_index}"
            cap.release()
            continue

        # Best-effort configuration
        _try_set_autofocus(cap, autofocus)
        if width:
            _set_if_supported(cap, "CAP_PROP_FRAME_WIDTH", width)
        if height:
            _set_if_supported(cap, "CAP_PROP_FRAME_HEIGHT", height)
        if fps:
            _set_if_supported(cap, "CAP_PROP_FPS", fps)

        # Exposure handling
        note = "unspecified"
        frame = None

        if exposure_mode == "manual":
            # Force manual value if provided; otherwise leave current setting.
            _try_set_autoexposure(cap, False)
            if exposure_value is not None:
                _set_if_supported(cap, "CAP_PROP_EXPOSURE", exposure_value)
            # Brief settle
            for _ in range(max(0, warmup)):
                cap.read()
            ok, fr = cap.read()
            if ok and fr is not None:
                frame = fr
                note = f"manual EXP={exposure_value if exposure_value is not None else 'curr'}"
            else:
                note = "manual-failed"

        elif exposure_mode == "auto":
            _try_set_autoexposure(cap, True)
            for _ in range(max(0, warmup)):
                cap.read()
            ok, fr = cap.read()
            if ok and fr is not None:
                frame = fr
                note = "auto"
            else:
                note = "auto-failed"

        else:  # calibrate (default)
            frame, note = _calibrate_exposure(
                cap=cap,
                warmup_frames=max(0, warmup),
                target_mean=float(target_mean),
                max_highlights=float(max_highlights),
                calib_tries=max(1, calib_tries),
                calib_warmup=max(0, calib_warmup),
                timeout_s=float(max(timeout_s, 1.0)),
            )

        # If we have a frame, optionally choose the sharpest of N around it
        best = frame
        best_score = _variance_of_laplacian(frame) if frame is not None else -1.0
        t_end = time.time() + max(0.0, timeout_s * 0.4)  # small extra budget
        for _ in range(max(1, frames - 1)):
            if time.time() > t_end:
                break
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            mean, hi, _ = _frame_stats(fr)
            # Reject obviously blown frames acquired mid-adjustment
            if _is_overexposed(mean, hi, target_mean, max_highlights):
                continue
            sc = _variance_of_laplacian(fr)
            if sc > best_score:
                best_score = sc
                best = fr

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if hasattr(cv2, "CAP_PROP_FRAME_WIDTH") else 0
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if hasattr(cv2, "CAP_PROP_FRAME_HEIGHT") else 0
        F = float(cap.get(cv2.CAP_PROP_FPS)) if hasattr(cv2, "CAP_PROP_FPS") else 0.0

        cap.release()
        if best is not None:
            return best, f"{backend_name}:{note}", (W, H, F)
        last_err = f"{backend_name}: failed to capture a valid frame"

    _fail(f"Error: camera capture failed — {last_err}")
    raise RuntimeError("unreachable")


def _list_cameras(max_index: int, backend_pref: str) -> None:
    backends = _backend_codes(backend_pref)
    print("Detected cameras:")
    found_any = False
    for idx in range(max(0, int(max_index)) + 1):
        opened = False
        for code in backends[:2]:
            try:
                cap = cv2.VideoCapture(idx, code)
            except Exception:
                continue
            if cap.isOpened():
                ok, frame = cap.read()
                W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if hasattr(cv2, "CAP_PROP_FRAME_WIDTH") else 0
                H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if hasattr(cv2, "CAP_PROP_FRAME_HEIGHT") else 0
                cap.release()
                if ok and frame is not None:
                    print(f"  index {idx}: READY  ({W}x{H})")
                    opened = True
                    found_any = True
                    break
            cap.release()
        if not opened:
            print(f"  index {idx}: not available")
    if not found_any:
        _fail("No available cameras found.")


# --------------------------------- CLI ------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract a coin from an image or camera with exposure-safe capture, save PNG with transparency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("input", nargs="?", help="Input image path (omit when using --camera).")
    ap.add_argument("output", nargs="?", help="Output PNG path (auto-named if omitted).")
    ap.add_argument("--min-radius", type=int, default=None, help="Minimum coin radius in pixels (auto if omitted).")
    ap.add_argument("--max-radius", type=int, default=None, help="Maximum coin radius in pixels (auto if omitted).")
    ap.add_argument("--pad", type=float, default=0.06, help="Padding around coin as fraction of radius.")
    ap.add_argument("--feather", type=int, default=2, help="Feather sigma (px) for alpha edge.")
    ap.add_argument("--debug", type=str, default=None, help="Directory to write debug images.")

    # Camera options
    ap.add_argument("--camera", action="store_true", help="Capture a single frame from a camera.")
    ap.add_argument("--cam-index", type=int, default=0, help="Camera index.")
    ap.add_argument("--backend", type=str, default="auto",
                    choices=["auto", "any", "msmf", "dshow", "avf", "v4l2", "gstreamer", "all"],
                    help="Preferred backend; 'auto' tries a safe prioritized sequence.")
    ap.add_argument("--width", type=int, default=None, help="Hint: desired capture width (px).")
    ap.add_argument("--height", type=int, default=None, help="Hint: desired capture height (px).")
    ap.add_argument("--fps", type=float, default=None, help="Hint: desired capture FPS.")
    ap.add_argument("--warmup", type=int, default=10, help="Initial frames to discard before capture.")
    ap.add_argument("--frames", type=int, default=5, help="Frames to sample; pick the sharpest acceptable.")
    ap.add_argument("--timeout", type=float, default=4.0, help="Max seconds for exposure settle + capture.")
    ap.add_argument("--autofocus", choices=["on", "off", "unset"], default="unset",
                    help="Try to toggle autofocus (best-effort).")
    ap.add_argument("--list-cameras", action="store_true", help="List camera indices and exit.")
    ap.add_argument("--list-max-index", type=int, default=5, help="Max index to probe when listing.")

    # Exposure control
    ap.add_argument("--exposure-mode", choices=["calibrate", "auto", "manual"], default="calibrate",
                    help="Exposure handling strategy.")
    ap.add_argument("--exposure-value", type=float, default=None,
                    help="Manual exposure value to set when --exposure-mode manual (backend-dependent units).")
    ap.add_argument("--target-mean", type=float, default=120.0,
                    help="Desired average brightness (0–255) used for calibration scoring.")
    ap.add_argument("--max-highlights", type=float, default=0.01,
                    help="Max allowed fraction of near-white pixels; higher implies overexposure.")
    ap.add_argument("--calib-tries", type=int, default=10,
                    help="Max exposure candidate values to try during calibration.")
    ap.add_argument("--calib-warmup", type=int, default=4,
                    help="Frames to discard after each exposure/gain change during calibration.")

    args = ap.parse_args()

    if args.list_cameras:
        _list_cameras(args.list_max_index, args.backend)
        return

    if args.camera:
        autofocus = {"on": True, "off": False, "unset": None}[args.autofocus]
        frame, backend_used, (W, H, F) = _capture_single_frame(
            cam_index=args.cam_index,
            backend_pref=args.backend,
            width=args.width,
            height=args.height,
            fps=args.fps,
            warmup=args.warmup,
            frames=args.frames,
            timeout_s=args.timeout,
            autofocus=autofocus,
            exposure_mode=args.exposure_mode,
            exposure_value=args.exposure_value,
            target_mean=args.target_mean,
            max_highlights=args.max_highlights,
            calib_tries=args.calib_tries,
            calib_warmup=args.calib_warmup,
        )
        out_path = Path(args.output) if args.output else _auto_filename(prefix="coin_cam", ext=".png")
        extract_coin_from_bgr(
            bgr=frame,
            out_path=out_path,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            pad=args.pad,
            feather_px=args.feather,
            debug_dir=Path(args.debug) if args.debug else None,
        )
        sys.stdout.write(f"Camera: index={args.cam_index}, backend={backend_used}, stream=({W}x{H}@{F:.1f}fps)\n")
        sys.stdout.write(f"Saved → {out_path}\n")
        return

    # File mode
    if not args.input:
        _fail("Error: input image path required (or use --camera).")
    in_path = Path(args.input)
    bgr = _read_color_image(in_path)
    out_path = Path(args.output) if args.output else _auto_filename(prefix=in_path.stem or "coin", ext=".png")
    extract_coin_from_bgr(
        bgr=bgr,
        out_path=out_path,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
        pad=args.pad,
        feather_px=args.feather,
        debug_dir=Path(args.debug) if args.debug else None,
    )
    sys.stdout.write(f"Saved → {out_path}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _fail(f"Unhandled error: {e}")
