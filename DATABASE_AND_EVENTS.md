# DATABASE_AND_EVENTS.md — Persistence, Schema & Crash Recovery

## 1. SQLite Schema (`out/visitors.db`, WAL Mode)

```sql
CREATE TABLE IF NOT EXISTS faces(
    face_id INTEGER PRIMARY KEY,
    created_video_s REAL,
    created_at TEXT,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY,
    face_id INTEGER,
    event TEXT,
    video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
    crop TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_face_time ON events(face_id, event, video_time_s);
```

## 2. Required `out/events.jsonl` Schema

```json
{"face_id": 1, "event": "entry", "video_time_s": 8.79, "bbox": [1768, 74, 1811, 127], "crop": "logs/entries/2026-11-29/1_entry_8.79.jpg"}
```

## 3. Event Lifecycle & Crop Storage

1. **Entry (`Visits.seen`):** Emitted when a recognised `face_id` opens a new visit (`entry_t`, `entry_bbox`, `entry_crop`).
2. **Exit (`Visits.expire` / `close_all`):** Emitted after `exit_grace_s` unseen (or at video EOF), stamped at the last sighting.
3. **Crop Paths:** `logs/entries/YYYY-MM-DD/<face_id>_entry_<t>.jpg` and `logs/exits/YYYY-MM-DD/<face_id>_exit_<t>.jpg`.

## 4. Crash Recovery & Consistency (`vcount/store.py`, `vcount/recovery.py`)

- **Write Order:** Atomic `.tmp.jpg` → `os.replace` crop write **before** SQLite `INSERT` commit → `events.jsonl` append + `os.fsync()` → `events.log` write.
- **Duplicate Prevention:** `Store._seen_events` deduplicates `(face_id, event, video_time_s)`.
- **Startup Reconciliation (`RecoveryManager.reconcile`):** Drops any torn trailing line in `events.jsonl` and backfills committed SQLite rows missing from `events.jsonl`.
- **Verified:** Passed `eval.py --kill-after 3` (`output_check.passed = true`, `problems = []`).
