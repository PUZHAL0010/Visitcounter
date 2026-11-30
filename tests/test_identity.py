"""Visitor identity manager tests (re-ID caching, registration, identity switch guard)."""
from pathlib import Path

import numpy as np

from vcount.detector import Detection
from vcount.identity import VisitorIdentityManager
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.tracker import Track


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_identity_registration_and_reid_caching(tmp_path: Path):
    class StubEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, _):
            self.calls += 1
            return _unit_vec(7)

    store = Store(tmp_path / "out")
    gal = Gallery(threshold=0.4)
    emb = StubEmbedder()
    mgr = VisitorIdentityManager(emb, gal, store, registration_min_quality=0.0, reid_interval_s=0.5)

    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    kps = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], dtype=np.float32)
    det = Detection(np.array([80, 80, 160, 160], dtype=np.float32), 0.95, kps)
    tr = Track(1, det, 0.0, 0.0, det.bbox.copy())

    assert mgr.should_recognise(tr, 0.0)
    mgr.recognise_or_register(tr, frame, 0.0, lambda f, b: f[80:160, 80:160].copy())
    assert tr.face_id == 1
    assert emb.calls == 1

    # Within reid_interval_s -> cached
    assert not mgr.should_recognise(tr, 0.3)
    # Past reid_interval_s -> re-verify
    assert mgr.should_recognise(tr, 0.6)
    store.close()
