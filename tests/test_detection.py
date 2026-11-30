"""Detection engine tests (session reuse, input validation, unmirroring)."""
from pathlib import Path

import numpy as np
import pytest

from vcount.detector import Detection, Detector
from vcount.pipeline import unmirror


def test_detector_rejects_non_multiple_of_32():
    with pytest.raises(ValueError, match="multiple of 32"):
        Detector("unused.onnx", input_size=600, conf=0.5, session=object())


def test_detector_reuses_provided_session():
    class FakeInput:
        name = "images"

    class FakeSession:
        def __init__(self):
            self.calls = 0

        def get_inputs(self):
            return [FakeInput()]

        def run(self, _, feed):
            self.calls += 1
            # Return empty detections across strides 8, 16, 32 (80, 40, 20)
            return [
                np.full((1, 80, 80, 80), -10.0, dtype=np.float32),
                np.full((1, 80, 40, 40), -10.0, dtype=np.float32),
                np.full((1, 80, 20, 20), -10.0, dtype=np.float32),
            ]

    sess = FakeSession()
    det = Detector("unused.onnx", input_size=640, conf=0.5, session=sess)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert det.detect(frame) == []
    assert det.detect(frame) == []
    assert sess.calls == 2
    assert det.session is sess


def test_unmirror_coordinates():
    kps = np.array([[10, 20], [30, 20], [20, 30], [12, 40], [28, 40]], dtype=np.float32)
    d = Detection(np.array([5, 10, 35, 50], dtype=np.float32), 0.9, kps)
    out = unmirror([d], width=100)
    assert len(out) == 1
    assert np.allclose(out[0].bbox, [65, 10, 95, 50])
    assert out[0].kps[0, 0] == pytest.approx(70.0)  # swapped left/right eye
    assert out[0].kps[1, 0] == pytest.approx(90.0)


def test_model_weights_config_untouched():
    cfg_text = Path("config.json").read_text(encoding="utf-8")
    assert "models/yolov8n-face.onnx" in cfg_text
    assert "models/w600k_mbf.onnx" in cfg_text
