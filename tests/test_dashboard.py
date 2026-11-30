"""Dashboard worker & helper tests (annotation rendering, credential masking)."""
import importlib.util
from pathlib import Path

import numpy as np

from vcount.detector import Detection
from vcount.tracker import Track

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_data_loader = _load_module("katovision_test_data_loader", DASHBOARD_DIR / "data_loader.py")
_worker = _load_module("katovision_test_worker", DASHBOARD_DIR / "worker.py")


def test_render_annotated_frame_draws_recognized_and_unknown():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    kps = np.zeros((5, 2), dtype=np.float32)
    t1 = Track(1, Detection(np.array([20, 20, 80, 90], dtype=np.float32), 0.91, kps), 0.0, 0.5, np.zeros(4), face_id=7)
    t2 = Track(2, Detection(np.array([150, 30, 210, 100], dtype=np.float32), 0.78, kps), 0.0, 0.5, np.zeros(4), face_id=None)
    vis = _worker.render_annotated_frame(frame, [t1, t2])
    assert vis.shape == frame.shape
    assert vis.sum() > 0


def test_mask_rtsp_credentials_hides_password():
    masked = _data_loader.mask_rtsp_credentials("rtsp://admin:supersecret@192.168.1.10:554/stream1")
    assert "supersecret" not in masked
    assert "admin" not in masked
    assert "192.168.1.10:554" in masked
