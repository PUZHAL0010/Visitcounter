# TESTING.md — KatoVision v1.0.0

## 1. Automated Test Suite (`python -m pytest -v`)
- **Result:** **`26/26 passed in 1.29s`** across:
  - `test_dashboard.py` (annotation rendering, RTSP credential masking)
  - `test_detection.py` (input validation, session reuse, unmirroring, original weights config)
  - `test_evaluation.py` (`eval.py` `check_output()` contract)
  - `test_events.py` & `test_pipeline.py` (entry/exit FSM, re-entry, deduplication, `PerformanceMonitor`)
  - `test_identity.py` & `test_recognition.py` (bounded `Gallery`, incremental matrix, `reid_interval_s` caching)
  - `test_ingest.py` (`probe_video`, no unnecessary re-encode)
  - `test_recovery.py` & `test_storage.py` (SQLite, `events.jsonl` schema, `events.log`, decodable crops, torn JSONL repair)
  - `test_source.py` (webcam index routing, RTSP reconnect, monotonic timestamp fallback)
  - `test_tracking.py` (IoU matrix, temporary occlusion, expiration, duplicate-track suppression)

## 2. End-to-End Validation (`python scripts/run_final_validation.py`)
1. **Models (`scripts/verify_models.py`):** **PASS** — Verified SHA-256 + `CPUExecutionProvider` + real-frame smoke test (`record_20250620_183903.mp4`).
2. **Dataset (`scripts/verify_dataset.py`):** **PASS** — `23/23` videos opened and decoded cleanly.
3. **Pytest (`python -m pytest -v`):** **PASS** (`26/26`).
4. **Evaluator + Crash Recovery (`eval.py --kill-after 3`):** **PASS** (`output_check.passed = true`).

## 3. Known Limitations
- Physical webcam soak test and live RTSP stream require connected hardware/stream URL (`BLOCKED` in offline environment).
- Full-dataset bbox Precision/Recall/F1 is `NOT VERIFIED` (supplied dataset has no ground-truth bbox labels).
