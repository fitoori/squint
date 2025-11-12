#!/usr/bin/env python3
"""
capture_fullres.py — Single full-res snapshot with auto-label (timestamp | camera | WxH)
- Chooses the largest supported resolution from v4l2-ctl.
- Preserves original aspect ratio (no resizing/cropping).
- Draws a readable label overlay without changing image size.
- Saves to output dir with deterministic, collision-safe filename.
"""

import argparse
import subprocess
import sys
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np


def _run(cmd: str, timeout: int = 5) -> str:
    try:
        out = subprocess.check_output(shlex.split(cmd), stderr=subprocess.STDOUT, timeout=timeout)
        return out.decode("utf-8", "replace")
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        return ""


def _parse_max_resolution(v4l2_text: str) -> Optional[Tuple[int, int]]:
    """
    Parses `v4l2-ctl --list-formats-ext` output and returns the (w,h) with the largest area.
    """
    sizes: List[Tuple[int, int]] = []
    for w, h in re.findall(r'(\d+)\s*x\s*(\d+)', v4l2_text):
        try:
            wi, hi = int(w), int(h)
            if wi > 0 and hi > 0:
                sizes.append((wi, hi))
        except ValueError:
            continue
    if not sizes:
        return None
    sizes.sort(key=lambda wh: (wh[0] * wh[1], wh[0]), reverse=True)
    return sizes[0]


def _camera_name(v4l2_desc: str) -> str:
    # Try "Card type" first, else first non-empty line
    m = re.search(r"Card\s+type\s*:\s*(.+)", v4l2_desc)
    if m:
        return m.group(1).strip()
    for line in v4l2_desc.splitlines():
        line = line.strip()
        if line:
            return line[:64]
    return "Camera"


def _draw_label(img: np.ndarray, text: str) -> None:
    """
    Draws a legible label at the bottom-left. Does not change image size/aspect ratio.
    """
    if img is None or img.size == 0:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, min(img.shape[1], img.shape[0]) / 1600.0)
    thickness = max(1, int(round(2 * scale)))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = max(6, int(round(8 * scale)))
    x, y = pad, img.shape[0] - pad
    # Background box for readability
    x2, y2 = x + tw + pad, y + baseline + pad
    y1 = y - th - pad // 2
    cv2.rectangle(img, (x - pad // 2, y1), (x2, y2), (0, 0, 0), thickness=-1)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _set_fourcc(cap: cv2.VideoCapture, preferred: List[str]) -> None:
    for four in preferred:
        try:
            fourcc = cv2.VideoWriter_fourcc(*four)
            if cap.set(cv2.CAP_PROP_FOURCC, fourcc):
                # Read back; if it "sticks", keep it.
                got = int(cap.get(cv2.CAP_PROP_FOURCC))
                if got == fourcc:
                    return
        except Exception:
            continue


def _warmup(cap: cv2.VideoCapture, frames: int = 5) -> None:
    for _ in range(frames):
        ok, _ = cap.read()
        if not ok:
            break


def capture_once(device: str, outdir: Path, basename: Optional[str], ext: str, timeout_ms: int) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)

    # Query formats and device name
    v4l2_list = _run(f"v4l2-ctl --device={shlex.quote(device)} --list-formats-ext")
    v4l2_desc = _run(f"v4l2-ctl --device={shlex.quote(device)} -D")
    cam_name = _camera_name(v4l2_desc) if v4l2_desc else "Camera"

    # Choose max resolution (fall back later if parsing fails)
    target = _parse_max_resolution(v4l2_list)

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video device: {device}")

    # Prefer compressed MJPG first (UVC cams), then YUYV
    _set_fourcc(cap, ["MJPG", "YUYV"])

    if target:
        w, h = target
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))

    # Set a sane buffer + timeout
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    cap.set(cv2.CAP_PROP_FPS, 30)

    _warmup(cap, frames=6)

    cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 0)  # no-op for cameras, harmless

    # Try to read a single frame with a small polling loop
    frame: Optional[np.ndarray] = None
    deadline = cv2.getTickCount() + (timeout_ms / 1000.0) * cv2.getTickFrequency()
    while cv2.getTickCount() < deadline:
        ok, frm = cap.read()
        if ok and frm is not None and frm.size:
            frame = frm
            break
        cv2.waitKey(10)

    cap.release()

    if frame is None or frame.size == 0:
        raise RuntimeError("Failed to capture a frame from the camera.")

    # Confirm actual resolution
    actual_h, actual_w = frame.shape[:2]
    if actual_w <= 0 or actual_h <= 0:
        raise RuntimeError("Captured frame has invalid dimensions.")

    # Build label (local time with TZ)
    now = datetime.now().astimezone()
    label = f"{now.strftime('%Y-%m-%d %H:%M:%S %Z')} | {cam_name} | {actual_w}x{actual_h}"

    # Draw label overlay (does not alter aspect ratio)
    _draw_label(frame, label)

    # Filename
    stamp = now.strftime("%Y%m%d_%H%M%S")
    safe_name = (basename or "snapshot").strip().replace(" ", "_")
    filename = f"{safe_name}_{stamp}_{actual_w}x{actual_h}.{ext}"
    out_path = (outdir / filename).resolve()

    # Write image with safe defaults
    if ext.lower() in ("jpg", "jpeg"):
        ok = cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    elif ext.lower() == "png":
        ok = cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        raise ValueError("Unsupported extension. Use jpg or png.")

    if not ok or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError("Failed to save image to disk.")

    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Capture a single full-resolution image with an auto-label overlay.")
    p.add_argument("--device", default="/dev/video0", help="Video device path (default: /dev/video0).")
    p.add_argument("--outdir", default="captures", help="Output directory (created if needed).")
    p.add_argument("--name", default="snapshot", help="Base filename (no spaces).")
    p.add_argument("--ext", default="jpg", choices=["jpg", "png"], help="Output format.")
    p.add_argument("--timeout-ms", type=int, default=3000, help="Capture timeout in milliseconds.")
    args = p.parse_args()

    try:
        out = capture_once(
            device=args.device,
            outdir=Path(args.outdir),
            basename=args.name,
            ext=args.ext,
            timeout_ms=args.timeout_ms,
        )
        print(f"Saved → {out}")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
