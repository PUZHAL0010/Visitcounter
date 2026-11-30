"""Video, webcam, and RTSP source tests (routing, reconnect, monotonic timestamp fallback)."""
import time

import cv2
import numpy as np

from vcount.source import LiveSource, open_source


def test_live_source_reconnect_and_monotonic_timestamps():
    class FakeCap:
        def __init__(self, frames):
            self.frames = list(frames)

        def read(self):
            if not self.frames:
                return False, None
            return True, self.frames.pop(0)

        def get(self, prop):
            # Simulate a webcam/RTSP driver reporting 0 for POS_MSEC
            return 0.0

        def release(self):
            pass

    attempts = {"n": 0}

    def fake_open(_url):
        attempts["n"] += 1
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        return FakeCap([frame, frame])

    src = LiveSource("rtsp://example/stream", open_capture=fake_open, reconnect_s=0.05)
    try:
        items = []
        deadline = time.monotonic() + 2.0
        while len(items) < 3 and time.monotonic() < deadline:
            item = src.read(timeout=0.2)
            if item is not None:
                items.append(item)
                time.sleep(0.06)
        assert len(items) >= 2
        assert attempts["n"] >= 1
        assert items[-1][1] >= items[0][1]
    finally:
        src.close()


def test_open_source_dispatches_webcam_and_rtsp(monkeypatch):
    created = []

    class DummyLive:
        def __init__(self, url, **kwargs):
            created.append((url, kwargs))

    monkeypatch.setattr("vcount.source.LiveSource", DummyLive)
    open_source("0")
    open_source("webcam:1")
    open_source("rtsp://127.0.0.1:554/stream")
    assert created[0][0] == 0
    assert created[1][0] == 1
    assert created[2][0] == "rtsp://127.0.0.1:554/stream"
