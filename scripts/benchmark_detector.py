"""Benchmark the preserved YOLOv8n-face detector across input resolutions and low-light enhancements.

Usage:
    python scripts/benchmark_detector.py --source data/record_20250620_190324.mp4 --frames 220,225,353,354
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.detector import Detector  # noqa: E402
from vcount.models import _session, set_threads  # noqa: E402


def apply_clahe_bgr(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def apply_gamma_bgr(frame: np.ndarray, gamma: float = 1.4) -> np.ndarray:
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(frame, table)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/record_20250620_190324.mp4")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--frames", default="220,225,353,354")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    det_model = str(cfg_path.parent / cfg["models"]["detector"])
    sess = _session(det_model, set_threads(cfg["num_threads"]))
    targets = sorted({int(x.strip()) for x in args.frames.split(",") if x.strip()})

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"ERROR: cannot open {args.source}")
        return 1

    sampled = []
    idx = 0
    max_idx = max(targets)
    while idx <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in targets:
            sampled.append((idx, frame))
        idx += 1
    cap.release()

    if not sampled:
        print("ERROR: no frames sampled")
        return 1

    variants = [
        ("orig_640", 640, lambda f: f),
        ("orig_960", 960, lambda f: f),
        ("clahe_640", 640, apply_clahe_bgr),
        ("gamma1.4_640", 640, apply_gamma_bgr),
    ]

    for name, size, fn in variants:
        det = Detector(det_model, size, cfg["det_conf"], session=sess)
        times_ms, det_counts, confs, min_px = [], 0, [], []
        for _, frame in sampled:
            t0 = time.perf_counter()
            inp = fn(frame)
            dets = det.detect(inp)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            det_counts += len(dets)
            confs.extend(d.score for d in dets)
            min_px.extend(d.size for d in dets)
        mean_ms = float(np.mean(times_ms))
        mean_conf = float(np.mean(confs)) if confs else 0.0
        smallest = float(np.min(min_px)) if min_px else 0.0
        print(f"{name:14s} | dets={det_counts:2d} | mean_conf={mean_conf:.3f} | min_face_px={smallest:5.1f} | mean_ms={mean_ms:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
