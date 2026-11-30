# TESTING_REPORT.md — KatoVision Automated Test Suite

## Test Modules (`tests/`)

| Test File | Coverage |
|---|---|
| `tests/conftest.py` | Ensures repository root is on `sys.path` |
| `tests/test_detection.py` | Detector input validation, session reuse, unmirroring, original weights config check |
| `tests/test_recognition.py` | Bounded `Gallery` (`max_per_id`), anchor preservation, incremental cosine matrix |
| `tests/test_tracking.py` | IoU matrix, temporary occlusion survival, track expiration |
| `tests/test_identity.py` | Registration and `reid_interval_s` embedding caching |
| `tests/test_events.py` | Entry/exit state machine, grace period, re-entry |
| `tests/test_storage.py` | SQLite, `events.jsonl` schema, `events.log`, decodable JPEG crops |
| `tests/test_recovery.py` | Torn JSONL repair & DB-to-JSONL backfill on restart |
| `tests/test_source.py` | Webcam index parsing, RTSP/stream reconnect, monotonic timestamp fallback |
| `tests/test_pipeline.py` | End-to-end unit & deduplication checks |
| `tests/test_evaluation.py` | `eval.py` `check_output()` contract verification |

## Execution

```powershell
pytest -v
python eval.py --source data/<video>.mp4 --config config.json --out out/ --kill-after 3
```
