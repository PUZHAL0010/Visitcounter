"""Video ingestion & compatibility tests (probe_video, no unnecessary re-encode, error handling)."""
from pathlib import Path

import cv2
import numpy as np

from vcount.ingest import prepare_uploaded_video, probe_video


def test_probe_video_missing_and_empty(tmp_path: Path):
    res_missing = probe_video(tmp_path / "does_not_exist.mp4")
    assert not res_missing.ok and "not found" in res_missing.error.lower()

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    res_empty = probe_video(empty)
    assert not res_empty.ok and "empty" in res_empty.error.lower()


def test_prepare_uploaded_video_skips_reencode_when_readable(tmp_path: Path):
    vid = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    usable, temp_deriv, err = prepare_uploaded_video(vid, tmp_path / "deriv")
    assert err == ""
    assert usable == str(vid)
    assert temp_deriv is None
