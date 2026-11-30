"""Database manager: SQLite persistence with WAL mode and safe transactions."""
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA = """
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
    x1 INTEGER,
    y1 INTEGER,
    x2 INTEGER,
    y2 INTEGER,
    crop TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_face_time ON events(face_id, event, video_time_s);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite connection, schema, transactions, and duplicate-safe event writes."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def load_faces(self) -> list[tuple[int, np.ndarray]]:
        rows = self.conn.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb: np.ndarray, video_s: float) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
                (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
            )
            return cur.lastrowid

    def has_event(self, face_id: int, event: str, video_time_s: float) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM events WHERE face_id=? AND event=? AND video_time_s=? LIMIT 1",
            (face_id, event, round(float(video_time_s), 2)),
        ).fetchone()
        return row is not None

    def add_event(self, face_id: int, event: str, video_time_s: float, bbox: list[int], crop_rel: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (face_id, event, round(float(video_time_s), 2), *bbox, crop_rel, now_iso()),
            )

    def fetch_events_ordered(self):
        return self.conn.execute(
            "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id"
        ).fetchall()

    def count_faces(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])

    def commit_if_needed(self) -> None:
        if self.conn.in_transaction:
            self.conn.commit()

    def close(self) -> None:
        self.commit_if_needed()
        self.conn.close()
