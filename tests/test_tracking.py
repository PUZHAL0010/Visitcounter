"""Tracking engine tests (IoU matching, occlusion, expiration)."""
import numpy as np

from vcount.detector import Detection
from vcount.tracker import Tracker, iou


def test_iou_matrix_exact():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    m = iou(a, b)
    assert m.shape == (1, 2)
    assert m[0, 0] > 0.99 and m[0, 1] < 1e-6


def test_tracker_handles_temporary_occlusion_and_expiration():
    tr = Tracker(max_age_s=1.0, iou_threshold=0.3)
    kps = np.zeros((5, 2), dtype=np.float32)
    d = Detection(np.array([10, 10, 50, 50], dtype=np.float32), 0.9, kps)

    _, new, _ = tr.update([d], 0.0)
    tid = new[0].track_id

    # Brief disappearance (< max_age_s) keeps track alive
    matched, new, removed = tr.update([], 0.5)
    assert not matched and not new and not removed
    assert len(tr.tracks) == 1

    # Reappearance within max_age_s re-associates same track_id
    matched, new, removed = tr.update([d], 0.8)
    assert len(matched) == 1 and matched[0].track_id == tid

    # Long absence (> max_age_s) expires track
    matched, new, removed = tr.update([], 2.5)
    assert len(removed) == 1 and not tr.tracks


def test_tracker_prevents_duplicate_track_on_overlapping_detection():
    tr = Tracker(max_age_s=1.0, iou_threshold=0.3)
    kps = np.zeros((5, 2), dtype=np.float32)
    d_main = Detection(np.array([100, 100, 160, 160], dtype=np.float32), 0.9, kps)
    d_dup = Detection(np.array([110, 110, 150, 150], dtype=np.float32), 0.6, kps)

    tr.update([d_main], 0.0)
    matched, new, _ = tr.update([d_main, d_dup], 0.1)
    assert len(matched) == 1
    assert len(new) == 0
    assert len(tr.tracks) == 1
