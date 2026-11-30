# OPTIMIZATION.md — KatoVision v1.0.0

See [RESULTS.md](RESULTS.md) for full before/after scorecards.

## Summary of High-Impact CPU Optimisations

1. **YOLO ONNX Session Reuse (`vcount/models.py`, `vcount/detector.py`)**: Created once at startup (`CPUExecutionProvider`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, capped default `min(cpu_count, 4)` threads) with pre-allocated letterbox canvas (`self._last_hw` guard) and `self._dfl_bins`.
2. **Bounded `Prefetcher` (`vcount/pipeline.py`)**: `PREFETCH_FRAMES=8` for recorded videos (`depth=1` for `LiveSource` webcam/RTSP), cutting `p50` latency from `1731.9 ms` to `257.6–288.7 ms` and peak RAM from `943 MB` to `473–479 MB` (`-49.5%`).
3. **Geometric Quality Pre-Check (`vcount/identity.py`)**: Checks `det.score`, `det.size`, and `frontalness(det.kps)` before running `align_face()` + `sharpness()`.
4. **Gallery & Re-ID Caching (`vcount/recognition.py`, `vcount/identity.py`)**: Fixed unbounded `Gallery.embs` list growth (`max_per_id=8`), added incremental matrix row updates, and cached confirmed track embeddings (`reid_interval_s=0.5s`, `max_embeds_per_frame=3`).
5. **Mirror Fallback Optimization (`vcount/detector.py`, `vcount/pipeline.py`)**: `detect(..., mirror=True)` flips the already-resized `640x360` image instead of copying 12–24 MB full-res frames, and runs strictly at `mirror_fallback_interval=3`.
6. **Duplicate Box/Track Prevention (`vcount/detector.py`, `vcount/tracker.py`)**: Suppresses shifted overlapping detections/tracks on the same face (`inter / min_area >= 0.50` / `0.45`).
7. **Dashboard Preview & Encoding (`dashboard/worker.py`, `dashboard/app.py`)**: Streams `960px` JPEG bytes (`latest_jpeg`), makes MP4 recording opt-in, and caches DB reads (`0.8s`).
