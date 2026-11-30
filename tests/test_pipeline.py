"""Unit and reliability tests for KatoVision core modules (no model weights required)."""
import json
import sqlite3
from pathlib import Path

import numpy as np

from vcount.detector import Detection
from vcount.identity import VisitorIdentityManager
from vcount.perf import PerformanceMonitor
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Event, Visits


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_gallery_bounded_and_incremental():
    g = Gallery(threshold=0.5, max_per_id=4)
    e0 = _unit_vec(1)
    g.add(1, e0)
    for s in range(2, 12):
        g.add(1, _unit_vec(s))
    assert len(g.embs[1]) == 4
    # Registration embedding at index 0 must be preserved
    assert np.allclose(g.embs[1][0], e0)
    fid, sim = g.match(e0)
    assert fid == 1 and sim > 0.99


def test_tracker_match_and_expire():
    tr = Tracker(max_age_s=1.0)
    kps = np.zeros((5, 2), dtype=np.float32)
    d1 = Detection(np.array([10, 10, 50, 50], dtype=np.float32), 0.9, kps)
    matched, new, removed = tr.update([d1], 0.0)
    assert len(new) == 1 and not matched and not removed

    d2 = Detection(np.array([12, 12, 52, 52], dtype=np.float32), 0.9, kps)
    matched, new, removed = tr.update([d2], 0.5)
    assert len(matched) == 1 and not new and not removed

    matched, new, removed = tr.update([], 2.0)
    assert len(removed) == 1 and not tr.tracks


def test_visits_entry_exit_and_close_all():
    v = Visits(exit_grace_s=2.0)
    bbox = np.array([0, 0, 20, 20], dtype=np.float32)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    ev1 = v.seen(1, 1.0, bbox, crop, 1.0, bbox, crop)
    assert ev1 is not None and ev1.event == "entry"
    assert v.seen(1, 2.0, bbox, crop, 1.0, bbox, crop) is None
    assert v.expire(3.5) == []
    exits = v.expire(4.5)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 2.0

    v.seen(2, 5.0, bbox, crop, 5.0, bbox, crop)
    closed = v.close_all()
    assert len(closed) == 1 and closed[0].face_id == 2 and closed[0].event == "exit"


def test_store_crash_recovery_and_dedup(tmp_path: Path):
    out = tmp_path / "out"
    store = Store(out)
    emb = _unit_vec(42)
    fid = store.add_face(emb, 1.0)
    crop = np.full((32, 32, 3), 128, dtype=np.uint8)
    ev = Event(fid, "entry", 1.25, np.array([10, 10, 42, 42]), crop)
    store.add_event(ev)
    # Duplicate event at same timestamp must be ignored
    store.add_event(ev)
    store.flush()
    store.close()

    # Simulate a torn JSONL line (crash mid-write) and missing last event line
    jsonl_path = out / "events.jsonl"
    jsonl_path.write_text('{"face_id": 999, "broken": ', encoding="utf-8")

    # Reopen store -> RecoveryManager must drop torn line and restore committed DB row
    store2 = Store(out)
    store2.close()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["face_id"] == fid and lines[0]["event"] == "entry"
    assert (out / lines[0]["crop"]).exists()

    conn = sqlite3.connect(out / "visitors.db")
    count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    conn.close()
    assert count == 1


def test_identity_manager_reid_interval(tmp_path: Path):
    class DummyEmbedder:
        def embed(self, aligned):
            return _unit_vec(7)

    store = Store(tmp_path / "out")
    gal = Gallery(threshold=0.4)
    mgr = VisitorIdentityManager(DummyEmbedder(), gal, store, registration_min_quality=0.5, reid_interval_s=0.5)
    tr = Tracker(1.0)
    kps = np.zeros((5, 2), dtype=np.float32)
    _, new, _ = tr.update([Detection(np.array([0, 0, 50, 50], dtype=np.float32), 0.9, kps)], 0.0)
    track = new[0]
    assert mgr.should_recognise(track, 0.0) is True
    track.face_id = 1
    track.last_rec_t = 0.0
    assert mgr.should_recognise(track, 0.2) is False
    assert mgr.should_recognise(track, 0.6) is True
    store.close()


def test_performance_monitor_summary():
    mon = PerformanceMonitor()
    mon.record_frame(mon.start_time)
    s = mon.summary(frames_read=1)
    assert s["frames_read"] == 1
    assert s["frames_processed"] == 1
    assert "fps" in s and "latency_ms_p50" in s
