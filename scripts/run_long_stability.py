"""30-minute looped stability test logging per-minute FPS, latency, RAM, threads, DB & log sizes.

Explicitly documents that this is a looped video benchmark with monotonic timestamp offsets.

Usage:
    python scripts/run_long_stability.py --source data/record_20250620_190324.mp4 --minutes 30
"""
import argparse
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.models import load_models  # noqa: E402
from vcount.pipeline import Pipeline  # noqa: E402
from vcount.source import VideoSource  # noqa: E402
from vcount.store import Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/record_20250620_190324.mp4")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--minutes", type=float, default=30.0)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["models"] = {k: str(cfg_path.parent / v) for k, v in cfg["models"].items()}

    target_s = args.minutes * 60.0
    proc = psutil.Process()

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        store = Store(out_dir)
        detector, embedder = load_models(cfg)
        pipeline = Pipeline(cfg, detector, embedder, store)

        t_start = time.perf_counter()
        last_report = t_start
        minute_lats: list[float] = []
        minute_frames = 0
        t_offset = 0.0
        last_video_t = 0.0
        loop_num = 0

        print(f"Starting {args.minutes:.1f}-minute looped stability run on {args.source}")
        try:
            while (time.perf_counter() - t_start) < target_s:
                loop_num += 1
                src = VideoSource(args.source)
                try:
                    while (time.perf_counter() - t_start) < target_s:
                        item = src.read()
                        if item is None:
                            break
                        frame, vt, rt = item
                        last_video_t = t_offset + vt
                        p0 = time.perf_counter()
                        pipeline.process(frame, last_video_t)
                        p1 = time.perf_counter()
                        minute_lats.append((p1 - p0) * 1000.0)
                        minute_frames += 1

                        now = time.perf_counter()
                        if (now - last_report) >= 60.0:
                            elapsed_min = (now - t_start) / 60.0
                            fps = minute_frames / max(now - last_report, 1e-6)
                            arr = np.array(minute_lats, dtype=np.float64)
                            rss_mb = proc.memory_info().rss / (1024 * 1024)
                            db_kb = (out_dir / "visitors.db").stat().st_size / 1024.0 if (out_dir / "visitors.db").exists() else 0.0
                            log_kb = (out_dir / "events.log").stat().st_size / 1024.0 if (out_dir / "events.log").exists() else 0.0
                            print(
                                f"min={elapsed_min:5.1f} | loop={loop_num:2d} | fps={fps:5.2f} | "
                                f"p50={np.percentile(arr, 50):5.1f}ms p95={np.percentile(arr, 95):5.1f}ms | "
                                f"rss={rss_mb:6.1f}MB | threads={threading.active_count()} | "
                                f"tracks={len(pipeline.tracker.tracks)} | gallery={len(pipeline.gallery.embs)} | "
                                f"db={db_kb:6.1f}KB log={log_kb:6.1f}KB"
                            )
                            last_report = now
                            minute_lats.clear()
                            minute_frames = 0
                finally:
                    src.close()
                t_offset = last_video_t + 0.04
        finally:
            pipeline.finish()
            store.close()

    print("Long-duration stability test completed cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
