# ARCHITECTURE.md — KatoVision System Architecture

## 1. End-to-End Pipeline

```
Video / Webcam / RTSP (vcount/source.py)
  └─> Prefetcher (depth=8 video, depth=1 live, vcount/pipeline.py)
        └─> Detector (YOLOv8n-face, reused ONNX session, vcount/detector.py)
              └─> Tracker (IoU association + duplicate suppression, vcount/tracker.py)
                    └─> VisitorIdentityManager (vcount/identity.py)
                          ├─> Geometric quality pre-check + Umeyama 112x112 align (vcount/align.py)
                          ├─> Embedder (ArcFace w600k_mbf, vcount/recognition.py)
                          └─> Gallery (bounded max_per_id=8, incremental cosine matrix)
                    └─> Visits (entry/exit FSM with exit_grace_s, vcount/visits.py)
                          └─> Store (vcount/store.py)
                                ├─> FileLoggingManager (atomic .tmp JPEG + JSONL fsync + events.log)
                                ├─> DatabaseManager (SQLite WAL + idx_events_face_time)
                                └─> RecoveryManager (JSONL <-> DB reconciliation)
```

## 2. Module Responsibilities

| Module | Responsibility |
|---|---|
| `run.py`, `eval.py` | CLI entry point, signal handling, external scorecard & `--kill-after` evaluator |
| `vcount/source.py` | `VideoSource` (MP4/video) and `LiveSource` (webcam index / RTSP + auto-reconnect + monotonic timestamp fallback) |
| `vcount/models.py` | `CPUExecutionProvider` session creation (`ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, capped default threads) |
| `vcount/detector.py` | YOLOv8n-face letterbox preprocessing, DFL decoding, NMS, duplicate-box suppression |
| `vcount/align.py` | 5-landmark Umeyama similarity transform and quality scoring |
| `vcount/recognition.py` | ArcFace 512-d L2-normalised embeddings and bounded incremental `Gallery` |
| `vcount/identity.py` | Track-level Re-ID caching (`reid_interval_s=0.5s`) and simultaneous `active_face_ids` guard |
| `vcount/tracker.py` | Greedy IoU matching, duplicate-track suppression, `max_age_s` expiration |
| `vcount/visits.py` | Single entry/exit per visit with `exit_grace_s` and EOF `close_all()` |
| `vcount/db.py`, `logger.py`, `recovery.py`, `store.py` | SQLite WAL persistence, atomic crop writes, JSONL reconciliation |
| `vcount/perf.py` | Per-frame latency, stage latency breakdown, and `metrics.json` summary |
| `dashboard/` & `dashboard.py` | Optional Dark Navy Streamlit UI with background `AnalysisWorker` (never imported by `eval.py`) |
