# REPOSITORY_ANALYSIS.md — KatoVision Repository Audit

## 1. Repository Overview

The `visitor-counter` repository implements a CPU-only, face-based visitor counting pipeline using:
- **Detection:** YOLOv8n-face (`models/yolov8n-face.onnx`, 5 facial landmarks)
- **Alignment:** Umeyama similarity transform to 112×112 ArcFace template (`vcount/align.py`)
- **Recognition:** InsightFace ArcFace MobileFaceNet (`models/w600k_mbf.onnx`, 512-d L2-normalised embeddings)
- **Tracking:** Greedy IoU tracker (`vcount/tracker.py`)
- **Visit State Machine:** Entry/exit FSM with `exit_grace_s` (`vcount/visits.py`)
- **Persistence:** SQLite (`visitors.db`), `events.jsonl`, `events.log`, and JPEG crops (`logs/entries/`, `logs/exits/`)
- **Evaluation:** `eval.py` subprocess scorecard (Speed, Latency, CPU, Memory, Output check, `--kill-after` crash test)

## 2. Entry Points & Execution Commands

- Main pipeline: `python run.py --source <video_or_rtsp> --config config.json --out out/`
- Evaluation scorecard: `python eval.py --source <video> --config config.json --out out/`
- Model download: `python scripts/download_models.py`

## 3. Configuration (`config.json`)

- `num_threads`: `0` (CPU threads)
- `detection_frame_skip`: `2`
- `det_input_size`: `640`
- `det_conf`: `0.5`
- `min_face_px`: `32`
- `track_max_age_s`: `1.0`
- `exit_grace_s`: `2.0`
- `registration_min_quality`: `0.5`
- `match_threshold`: `0.4`
- `models`: `models/yolov8n-face.onnx`, `models/w600k_mbf.onnx`
