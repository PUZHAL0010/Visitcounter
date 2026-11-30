"""Stage-by-stage CPU profiler for KatoVision video processing (no pipeline changes).

Usage:
    python scripts/profile_4k.py --source data/video_sample1.mp4 --config config.json --max-frames 120
"""
import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.align import align_face, face_quality  # noqa: E402
from vcount.models import load_models  # noqa: E402
from vcount.recognition import Gallery  # noqa: E402
from vcount.tracker import Tracker  # noqa: E402


def _find_default_video() -> str | None:
    videos = sorted((ROOT / "data").glob("*.mp4"))
    if not videos:
        return None
    # Prefer the largest file (typically highest resolution / 4K) if no --source is given.
    return str(max(videos, key=lambda p: p.stat().st_size))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=None, help="Video path (defaults to largest .mp4 in data/)")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args()

    source = args.source or _find_default_video()
    if not source:
        print("ERROR: no .mp4 files found in data/")
        return 1

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg_path.parent
    cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}

    detector, embedder = load_models(cfg)
    gallery = Gallery(cfg["match_threshold"])
    tracker = Tracker(cfg["track_max_age_s"])
    skip = max(1, int(cfg["detection_frame_skip"]))

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: cannot open {source}")
        return 1

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    print(f"Profiling {Path(source).name}: {w}x{h} @ {fps:.2f} fps (up to {args.max_frames} frames)")

    timings = defaultdict(list)
    total_dets = 0
    total_embeds = 0

    with tempfile.TemporaryDirectory() as tmp:
        writer = cv2.VideoWriter(str(Path(tmp) / "out.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        t_wall_start = time.perf_counter()
        idx = 0
        while idx < args.max_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break
            timings["decode_ms"].append((t1 - t0) * 1000.0)
            video_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            idx += 1

            if (idx - 1) % skip == 0:
                td0 = time.perf_counter()
                dets = detector.detect(frame)
                td1 = time.perf_counter()
                timings["yolo_detect_ms"].append((td1 - td0) * 1000.0)
                dets = [d for d in dets if d.size >= cfg["min_face_px"]]
                total_dets += len(dets)

                tt0 = time.perf_counter()
                matched, new, _ = tracker.update(dets, video_t)
                tt1 = time.perf_counter()
                timings["tracker_ms"].append((tt1 - tt0) * 1000.0)

                ta_ms = 0.0
                te_ms = 0.0
                tg_ms = 0.0
                for tr in matched + new:
                    a0 = time.perf_counter()
                    aligned = align_face(frame, tr.det)
                    q = face_quality(tr.det, aligned)
                    a1 = time.perf_counter()
                    ta_ms += (a1 - a0) * 1000.0
                    if q >= cfg["registration_min_quality"]:
                        e0 = time.perf_counter()
                        emb = embedder.embed(aligned)
                        e1 = time.perf_counter()
                        te_ms += (e1 - e0) * 1000.0
                        total_embeds += 1
                        g0 = time.perf_counter()
                        gallery.match(emb)
                        g1 = time.perf_counter()
                        tg_ms += (g1 - g0) * 1000.0
                timings["align_quality_ms"].append(ta_ms)
                timings["arcface_embed_ms"].append(te_ms)
                timings["gallery_match_ms"].append(tg_ms)

            tw0 = time.perf_counter()
            vis = frame.copy()
            for tr in tracker.tracks:
                x1, y1, x2, y2 = [int(v) for v in tr.det.bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (94, 197, 34), 2)
            writer.write(vis)
            tw1 = time.perf_counter()
            timings["annotate_and_encode_ms"].append((tw1 - tw0) * 1000.0)

        writer.release()
        wall_s = time.perf_counter() - t_wall_start
    cap.release()

    print(f"\nProcessed {idx} frames in {wall_s:.2f}s ({idx / max(wall_s, 1e-9):.2f} fps)")
    print(f"Total detections: {total_dets}, Total embeddings: {total_embeds}, Active tracks at end: {len(tracker.tracks)}")
    print("\nStage breakdown (mean ms per call):")
    for k, vals in timings.items():
        arr = np.array(vals, dtype=np.float64)
        print(f"  {k:26s} mean={arr.mean():7.2f} ms  p95={np.percentile(arr, 95):7.2f} ms  total={arr.sum():8.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
