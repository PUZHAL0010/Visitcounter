# OPTIMISATION_REPORT.md — KatoVision CPU Optimisations

## Implemented Optimisations (Preserving Original Weights & Output Schema)

1. **YOLO ONNX Session Reuse (`vcount/models.py`, `vcount/detector.py`)**:
   - Moved `ort.InferenceSession` creation from per-frame `Detector.detect()` to startup in `load_models(cfg)`.
   - Configured `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, and capped default `intra_op_num_threads` to `min(cpu_count, 4)` when `num_threads=0` to prevent thread oversubscription.
   - Pre-allocated `self._canvas` (`640x640x3`) and `self._dfl_bins`.

2. **Gallery Memory Leak Fix & Incremental Matrix (`vcount/recognition.py`)**:
   - Fixed `Gallery.add()` so `self.embs[face_id] = lst[:1] + lst[2:]` actually bounds per-visitor embeddings to `max_per_id=8`.
   - Added incremental row appending to `self._matrix` instead of rebuilding the full matrix on every update.

3. **Track-Based Re-ID Caching (`vcount/identity.py`, `vcount/tracker.py`, `vcount/pipeline.py`)**:
   - Identified tracks (`tr.face_id is not None`) skip redundant ArcFace embeddings for `reid_interval_s` (default `0.5s`) while still updating `visits.seen()` on every detection frame.

4. **Smart Mirror Fallback & Redundant Full-Frame PNG Removal (`vcount/pipeline.py`)**:
   - Disabled full-frame PNG writes (`save_full_frames=False` by default); JPEG crops remain always enabled.
   - Mirror-image fallback runs immediately when active tracks exist, or every `mirror_fallback_interval` (default `3`) empty detection cycles otherwise.

5. **Crash-Safe Persistence (`vcount/db.py`, `vcount/logger.py`, `vcount/recovery.py`, `vcount/store.py`)**:
   - Enabled SQLite WAL mode + `synchronous=NORMAL` with `idx_events_face_time`.
   - Writes JPEG crops atomically (`*.tmp.jpg` → `os.replace`) before SQLite commit, with `RecoveryManager.reconcile()` repairing torn JSONL lines on restart.

> **Benchmark Status:** Local execution of `eval.py --baseline baseline.json` is required to record exact before/after FPS, CPU, and RAM numbers in `RESULTS.md`.
