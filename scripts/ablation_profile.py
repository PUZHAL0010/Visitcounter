"""Controlled ablation & isolated detector-only benchmark (early vs late frames).

Usage:
    python scripts/ablation_profile.py --source data/record_20250620_190324.mp4 --config config.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.models import load_models  # noqa: E402
from vcount.tracker import Tracker  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/record_20250620_190324.mp4")
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["models"] = {k: str(cfg_path.parent / v) for k, v in cfg["models"].items()}
    detector, _ = load_models(cfg)
    skip = max(1, int(cfg["detection_frame_skip"]))

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"ERROR: cannot open {args.source}")
        return 1

    decode_early, decode_late = [], []
    det_early, det_late = [], []
    trk_early, trk_late = [], []
    tracker = Tracker(cfg["track_max_age_s"])

    idx = 0
    while True:
        td0 = time.perf_counter()
        ok, frame = cap.read()
        td1 = time.perf_counter()
        if not ok:
            break
        t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        idx += 1
        d_ms = (td1 - td0) * 1000.0
        if idx <= 150:
            decode_early.append(d_ms)
        elif idx >= 1350:
            decode_late.append(d_ms)

        if (idx - 1) % skip == 0:
            t0 = time.perf_counter()
            dets = detector.detect(frame)
            t1 = time.perf_counter()
            tracker.update([d for d in dets if d.size >= cfg["min_face_px"]], t_s)
            t2 = time.perf_counter()
            if idx <= 150:
                det_early.append((t1 - t0) * 1000.0)
                trk_early.append((t2 - t1) * 1000.0)
            elif idx >= 1350:
                det_late.append((t1 - t0) * 1000.0)
                trk_late.append((t2 - t1) * 1000.0)

    cap.release()
    cf = psutil.cpu_freq()
    print(f"Total frames: {idx} | End CPU freq: {round(cf.current, 0) if cf else 'n/a'} MHz")
    for label, vals in [
        ("decode_early_ms", decode_early),
        ("decode_late_ms", decode_late),
        ("det_only_early_ms", det_early),
        ("det_only_late_ms", det_late),
        ("track_early_ms", trk_early),
        ("track_late_ms", trk_late),
    ]:
        a = np.array(vals, dtype=np.float64)
        print(f"  {label:20s}: p50={np.percentile(a, 50):6.2f}  p95={np.percentile(a, 95):6.2f}  max={a.max():6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
