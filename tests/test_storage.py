"""Storage, database, JSONL schema, and crop persistence tests."""
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from vcount.store import Store
from vcount.visits import Event


def test_store_persists_db_jsonl_log_and_decodable_crop(tmp_path: Path):
    out = tmp_path / "out"
    store = Store(out)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    fid = store.add_face(emb, 2.0)
    crop = np.full((40, 40, 3), 180, dtype=np.uint8)
    store.add_event(Event(fid, "entry", 2.0, np.array([10, 10, 50, 50]), crop))
    store.add_event(Event(fid, "exit", 5.5, np.array([12, 12, 52, 52]), crop))
    store.close()

    jsonl_lines = [json.loads(line) for line in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(jsonl_lines) == 2
    for item in jsonl_lines:
        assert set(item.keys()) == {"face_id", "event", "video_time_s", "bbox", "crop"}
        assert cv2.imread(str(out / item["crop"])) is not None

    log_text = (out / "events.log").read_text(encoding="utf-8")
    for item in jsonl_lines:
        assert f"crop={item['crop']}" in log_text

    conn = sqlite3.connect(out / "visitors.db")
    rows = conn.execute("SELECT face_id, event, video_time_s, crop FROM events ORDER BY id").fetchall()
    conn.close()
    assert len(rows) == 2
