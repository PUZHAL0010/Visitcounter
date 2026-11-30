"""Diagnostic script: inspects real frames around frame 354 (14.10s) and earlier detections.

Runs the existing YOLOv8n-face detector at multiple confidence levels (plus mirror check)
without modifying config.json or pipeline behavior, and saves annotated diagnostic images.

Usage:
    python scripts/diagnose_detections.py --source data/record_20250620_190324.mp4 --out out/diagnostics
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.detector import Detector  # noqa: E402
from vcount.models import _session, set_threads  # noqa: E402
from vcount.pipeline import unmirror  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/record_20250620_190324.mp4")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="out/diagnostics")
    ap.add_argument("--frames", default="220,225,352,353,354,355,356")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    det_model = str(cfg_path.parent / cfg["models"]["detector"])
    n = set_threads(cfg["num_threads"])
    sess = _session(det_model, n)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_frames = {int(x.strip()) for x in args.frames.split(",") if x.strip()}

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"ERROR: cannot open {args.source}")
        return 1

    det_low = Detector(det_model, cfg["det_input_size"], conf=0.25, session=sess)

    idx = 0
    max_target = max(target_frames)
    while idx <= max_target:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if idx in target_frames:
            dets_025 = det_low.detect(frame)
            dets_mir = unmirror(det_low.detect(np.ascontiguousarray(frame[:, ::-1])), frame.shape[1])

            print(f"\nFrame {idx} (t={t_s:.2f}s, {frame.shape[1]}x{frame.shape[0]}):")
            for thr in (0.55, 0.50, 0.40, 0.25):
                kept = [d for d in dets_025 if d.score >= thr]
                print(f"  conf>={thr:.2f}: {len(kept)} det(s) -> " +
                      ", ".join(f"bbox={d.bbox.astype(int).tolist()} score={d.score:.3f} size={int(d.bbox[2]-d.bbox[0])}x{int(d.bbox[3]-d.bbox[1])}" for d in kept))
            kept_mir = [d for d in dets_mir if d.score >= 0.40]
            print(f"  mirror conf>=0.40: {len(kept_mir)} det(s) -> " +
                  ", ".join(f"bbox={d.bbox.astype(int).tolist()} score={d.score:.3f}" for d in kept_mir))

            vis = frame.copy()
            for d in dets_025:
                x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
                color = (0, 255, 0) if d.score >= cfg["det_conf"] else (0, 165, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f"{d.score:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imwrite(str(out_dir / f"frame_{idx}_t{t_s:.2f}.jpg"), vis)
        idx += 1

    cap.release()
    print(f"\nSaved diagnostic images to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
