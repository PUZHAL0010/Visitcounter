# SYSTEM_ARCHITECTURE.md — KatoVision Modular Architecture

## 1. Pipeline Data Flow

```
VideoSource / LiveSource (vcount/source.py)
  └─> Prefetcher (queue depth=48, vcount/pipeline.py)
        └─> Detector (YOLOv8n-face, reused ONNX session, vcount/detector.py)
              └─> Tracker (IoU association, vcount/tracker.py)
                    └─> VisitorIdentityManager (vcount/identity.py)
                          ├─> Align & Quality Gate (vcount/align.py)
                          ├─> Embedder (ArcFace w600k_mbf, vcount/recognition.py)
                          └─> Gallery (bounded incremental cosine matrix)
                    └─> Visits (entry/exit FSM, vcount/visits.py)
                          └─> Store (vcount/store.py)
                                ├─> FileLoggingManager (atomic JPEG + JSONL + events.log)
                                ├─> DatabaseManager (SQLite WAL + transactions)
                                └─> RecoveryManager (JSONL <-> DB reconciliation)
```

## 2. Module Responsibilities

| Module | Responsibility |
|---|---|
| `vcount/source.py` | Video file (`VideoSource`) and RTSP (`LiveSource` with auto-reconnect) |
| `vcount/models.py` | ONNX Runtime CPU session options (`ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`) |
| `vcount/detector.py` | YOLOv8n-face preprocessing, reused session inference, DFL + NMS decoding |
| `vcount/align.py` | 5-point Umeyama alignment & quality gate (score, size, sharpness, frontalness) |
| `vcount/recognition.py` | ArcFace embedding & bounded incremental `Gallery` |
| `vcount/identity.py` | Track-level re-identification caching & identity switching guard |
| `vcount/tracker.py` | IoU track lifecycle & expiration |
| `vcount/visits.py` | Entry/exit event generation with grace period |
| `vcount/db.py` | SQLite WAL database manager with indexes & duplicate checks |
| `vcount/logger.py` | Atomic `.tmp` crop writing, `events.jsonl` fsync, `events.log` |
| `vcount/recovery.py` | Crash recovery: drops torn JSONL lines & backfills from SQLite |
| `vcount/perf.py` | Per-frame latency, stage latency breakdown, CPU/RAM snapshots |
| `vcount/store.py` | Unified persistence facade preserving original API |
| `dashboard/` | Optional read-only Streamlit analytics dashboard (White & Blue theme) |
