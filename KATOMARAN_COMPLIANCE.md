# KATOMARAN_COMPLIANCE.md — KatoVision v1.0.0

## Hackathon Compliance Matrix (Katomaran Visitor Counter Challenge)

| # | Requirement | Implementation | Verification | Status |
|---|---|---|---|---|
| 1 | Keep original YOLO & ArcFace model weights | `config.json`, `scripts/download_models.py` | `scripts/verify_models.py` (`yolov8n-face.original.onnx` `d22820ff...`, `w600k_mbf.onnx` `9cc6e4a7...`) | **PASS** |
| 2 | CPU-only execution (`CPUExecutionProvider`) | `vcount/models.py`, `vcount/detector.py`, `vcount/recognition.py` | `verify_models.py` + `eval.py` | **PASS** |
| 3 | No video-specific hardcoding | `vcount/`, `run.py`, `eval.py` | All thresholds/paths from `config.json` & `--source` | **PASS** |
| 4 | Preserve README commands & `eval.py` | `run.py`, `eval.py`, `README.md` | `eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --kill-after 3` | **PASS** |
| 5 | `out/events.jsonl` exact 5 fields | `vcount/logger.py` | `face_id`, `event`, `video_time_s`, `bbox`, `crop` | **PASS** |
| 6 | 1 crop, 1 DB row, 1 `events.log` line per event + crash recovery | `vcount/store.py`, `db.py`, `recovery.py` | `eval.py --kill-after 3` (`output_check.passed = true`) | **PASS** |
| 7 | `RESULTS.md` with scorecards | `RESULTS.md` | Contains `29.82 → 34.68 / 33.08 / 31.16 FPS` scorecards | **PASS** |
| 8 | `README.md` with setup, `config.json`, CPU/GPU/RAM & attribution | `README.md` | Ends with `This project is a part of a hackathon run by https://katomaran.com` | **PASS** |
| 9 | Optional Frontend UI (does not interfere with `eval.py`) | `dashboard.py`, `dashboard/` | Standalone Streamlit app; `eval.py` never imports it | **PASS** |
| 10 | Live RTSP / webcam round | `vcount/source.py` | Unit-tested in `tests/test_source.py`; live hardware test requires live stream URL | **BLOCKED (hardware)** |
