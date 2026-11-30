"""File logging manager: handles events.log, events.jsonl, and dated face crop images."""
import json
import logging
import os
from datetime import datetime
from pathlib import Path

import cv2


class FileLoggingManager:
    """Manages human-readable events.log, JSONL event stream, and JPEG face crop persistence."""

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self.pending_lines: list[str] = []

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        if not self.log.handlers:
            self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
            self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.log.addHandler(self._handler)
        else:
            self._handler = self.log.handlers[0]

    def build_crop_rel(self, face_id: int, event: str, video_time_s: float) -> str:
        folder = "entries" if event == "entry" else "exits"
        return f"logs/{folder}/{datetime.now():%Y-%m-%d}/{face_id}_{event}_{video_time_s:.2f}.jpg"

    def write_crop(self, rel_path: str, crop) -> None:
        """Write face crop atomically before DB commit so crash recovery never sees a dangling crop path."""
        path = self.out / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        os.replace(tmp, path)

    def queue_jsonl(self, face_id: int, event: str, video_time_s: float, bbox: list[int], crop_rel: str) -> None:
        line = {
            "face_id": face_id,
            "event": event,
            "video_time_s": video_time_s,
            "bbox": bbox,
            "crop": crop_rel,
        }
        self.pending_lines.append(json.dumps(line))
        self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", video_time_s, event, face_id, bbox, crop_rel)

    def flush_jsonl(self) -> None:
        if self.pending_lines:
            self.jsonl.write("".join(line + "\n" for line in self.pending_lines))
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())
            self.pending_lines.clear()

    def save_frame(self, frame, ev) -> None:
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)

    def close(self) -> None:
        self.flush_jsonl()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()
