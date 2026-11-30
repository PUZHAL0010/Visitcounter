"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
from pathlib import Path

from .db import DatabaseManager
from .logger import FileLoggingManager
from .recovery import RecoveryManager


class Store:
    """Unified persistence facade coordinating DatabaseManager, RecoveryManager, and FileLoggingManager."""

    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self._db_mgr = DatabaseManager(self.out / "visitors.db")
        self.db = self._db_mgr.conn  # backward-compatible attribute for run.py
        self._recovery = RecoveryManager(self.out / "events.jsonl", self._db_mgr)
        self._recovery.reconcile()
        self._file_mgr = FileLoggingManager(self.out)
        self.log = self._file_mgr.log
        self._seen_events: set[tuple[int, str, float]] = set()

    def load_faces(self):
        return self._db_mgr.load_faces()

    def add_face(self, emb, video_s):
        return self._db_mgr.add_face(emb, video_s)

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        key = (ev.face_id, ev.event, t)
        if key in self._seen_events:
            return
        self._seen_events.add(key)

        bbox = [int(round(v)) for v in ev.bbox]
        rel = self._file_mgr.build_crop_rel(ev.face_id, ev.event, t)
        # Write crop first so any crash immediately after DB commit still has a valid crop on disk.
        self._file_mgr.write_crop(rel, ev.crop)
        self._db_mgr.add_event(ev.face_id, ev.event, t, bbox, rel)
        self._file_mgr.queue_jsonl(ev.face_id, ev.event, t, bbox, rel)

    def flush(self):
        """Commit any open transaction, append events.jsonl lines, and fsync."""
        self._db_mgr.commit_if_needed()
        self._file_mgr.flush_jsonl()

    def close(self):
        self.flush()
        self._db_mgr.close()
        self._file_mgr.close()

    def save_frame(self, frame, ev):
        self._file_mgr.save_frame(frame, ev)
