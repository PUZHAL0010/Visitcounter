"""Profile beginning, middle, and end stage latencies, CPU freq, and state sizes across a video run.

Usage:
    python scripts/profile_sustained.py --source data/record_20250620_190324.mp4 --config config.json
"""
import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.models import load_models  # noqa: E402
from vcount.perf import PerformanceMonitor  # noqa: E402
from vcount.pipeline import Pipeline, Prefetcher, END  # noqa: E402
from vcount.source import open_source  # noqa: E402
from vcount.store import Store  # noqa: E402


def _stats(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    a = np.array(vals, dtype=np.float64)
    return f"p50={np.percentile(a, 50):.2f} p95={np.percentile(a, 95):.2f} max={a.max():.2f} ms"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/record_20250620_190324.mp4")
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["models"] = {k: str(cfg_path.parent / v) for k, v in cfg["models"].items()}

    proc = psutil.Process()
    buckets = {"beginning": defaultdict(list), "middle": defaultdict(list), "end": defaultdict(list)}
    snapshots = []

    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp)
        detector, embedder = load_models(cfg)
        pipeline = Pipeline(cfg, detector, embedder, store)
        source = open_source(args.source)
        frames = Prefetcher(source)
        monitor = PerformanceMonitor()

        try:
            idx = 0
            while True:
                t_get0 = time.perf_counter()
                item = frames.get()
                if item is END:
                    break
                if item is None:
                    continue
                frame, video_t, read_t = item
                idx += 1
                t_proc0 = time.perf_counter()
                pipeline.process(frame, video_t, monitor=monitor)
                t_proc1 = time.perf_counter()
                monitor.record_frame(read_t)

                bucket = "beginning" if idx <= 150 else ("middle" if 650 <= idx <= 800 else ("end" if idx >= 1350 else None))
                if bucket:
                    buckets[bucket]["total_proc_ms"].append((t_proc1 - t_proc0) * 1000.0)
                    buckets[bucket]["queue_wait_ms"].append((t_proc0 - read_t) * 1000.0)
                    for stg in ("detection", "tracking", "recognition", "persistence"):
                        if monitor.stage_ms[stg]:
                            buckets[bucket][f"{stg}_ms"].append(monitor.stage_ms[stg][-1])

                if idx % 300 == 0:
                    cf = psutil.cpu_freq()
                    snapshots.append({
                        "frame": idx,
                        "mhz": round(cf.current, 0) if cf else None,
                        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
                        "tracks": len(pipeline.tracker.tracks),
                        "gallery_ids": len(pipeline.gallery.embs),
                    })
        finally:
            frames.close()
            source.close()
            pipeline.finish()
            store.close()

    summary = monitor.summary(source.frames_read)
    print(f"Overall FPS: {summary['fps']} | Wall: {summary['wall_s']}s")
    print(f"FPS by tenth: {summary['fps_by_tenth']}")
    for bname in ("beginning", "middle", "end"):
        print(f"\n[{bname.upper()}]")
        for k, vals in buckets[bname].items():
            print(f"  {k:18s}: {_stats(vals)}")
    print("\nResource & State Snapshots:", snapshots)
    return 0


if __name__ == "__main__":
    sys.exit(main())
