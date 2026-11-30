"""Recovery manager: reconciles events.jsonl against visitors.db after unexpected termination."""
import json
import os
from collections import Counter
from pathlib import Path


class RecoveryManager:
    """Repairs torn JSONL lines and backfills any committed DB events missing from events.jsonl."""

    def __init__(self, jsonl_path: Path, db_manager):
        self.jsonl_path = Path(jsonl_path)
        self.db = db_manager

    def reconcile(self) -> int:
        """Drop torn last line and append committed DB rows missing from events.jsonl. Returns repaired count."""
        if not self.jsonl_path.exists():
            return 0
        lines = []
        for raw in self.jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not raw.endswith("\n"):
                continue
            try:
                lines.append((raw, json.loads(raw)))
            except json.JSONDecodeError:
                continue

        have = Counter((d["face_id"], d["event"], d["video_time_s"]) for _, d in lines)
        missing = []
        for face_id, event, t, x1, y1, x2, y2, crop in self.db.fetch_events_ordered():
            if have[(face_id, event, t)] > 0:
                have[(face_id, event, t)] -= 1
            else:
                line = {
                    "face_id": face_id,
                    "event": event,
                    "video_time_s": t,
                    "bbox": [x1, y1, x2, y2],
                    "crop": crop,
                }
                missing.append(json.dumps(line) + "\n")

        if missing or len(lines) != len(self.jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True)):
            tmp = self.jsonl_path.with_name(self.jsonl_path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("".join(raw for raw, _ in lines) + "".join(missing))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.jsonl_path)
        return len(missing)
