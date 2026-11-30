"""Verify both YOLO detector and ArcFace recognizer ONNX models on CPUExecutionProvider.

Usage:
    python scripts/verify_models.py --config config.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vcount.align import align_face  # noqa: E402
from vcount.models import load_models  # noqa: E402

DETECTOR_ORIG_SHA256 = "d22820ff253677420e56562f8351955f741bfed7ab4960cf74aed543f52afeb5"
RECOGNIZER_SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--video", default=None, help="Optional video path for real-frame smoke test (defaults to first video in data/)")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    if not cfg_path.exists():
        print(f"[FAIL] config file not found: {cfg_path}")
        return 1

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg_path.parent
    cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}

    det_path = Path(cfg["models"]["detector"])
    rec_path = Path(cfg["models"]["recognizer"])

    hashes = {}
    for label, p in [("detector", det_path), ("recognizer", rec_path)]:
        if not p.exists():
            print(f"[FAIL] {label} missing: {p}")
            return 1
        size = p.stat().st_size
        if size == 0:
            print(f"[FAIL] {label} is empty (0 bytes): {p}")
            return 1
        hashes[label] = sha256_file(p)
        print(f"[OK] {label}: {p} ({size / (1024 * 1024):.2f} MB, sha256={hashes[label]})")

    if hashes["recognizer"] != RECOGNIZER_SHA256:
        print(f"[FAIL] recognizer sha256 mismatch: expected {RECOGNIZER_SHA256}, got {hashes['recognizer']}")
        return 1
    print("[OK] recognizer sha256 matches official buffalo_s w600k_mbf.onnx")

    det_orig = det_path.parent / "yolov8n-face.original.onnx"
    det_sha_file = det_path.parent / f"{det_path.name}.sha256"
    if not det_orig.exists():
        print(f"[FAIL] original detector backup missing: {det_orig}")
        return 1
    orig_sha = sha256_file(det_orig)
    if orig_sha != DETECTOR_ORIG_SHA256:
        print(f"[FAIL] original detector sha256 mismatch: expected {DETECTOR_ORIG_SHA256}, got {orig_sha}")
        return 1
    print(f"[OK] original detector sha256 matches pinned source ({orig_sha})")

    if not det_sha_file.exists():
        print(f"[FAIL] derived detector checksum file missing: {det_sha_file}")
        return 1
    expected_derived = det_sha_file.read_text(encoding="utf-8").strip()
    if hashes["detector"] != expected_derived:
        print(f"[FAIL] derived detector sha256 mismatch: expected {expected_derived}, got {hashes['detector']}")
        return 1
    print(f"[OK] derived detector sha256 matches recorded checksum ({expected_derived})")

    detector, embedder = load_models(cfg)
    det_providers = detector.session.get_providers()
    rec_providers = embedder.session.get_providers()
    if "CPUExecutionProvider" not in det_providers or "CPUExecutionProvider" not in rec_providers:
        print(f"[FAIL] CPUExecutionProvider missing: det={det_providers}, rec={rec_providers}")
        return 1

    print(f"[OK] detector session providers: {det_providers}")
    print(f"[OK] detector input: {[(i.name, i.shape) for i in detector.session.get_inputs()]}")
    print(f"[OK] detector outputs: {[(o.name, o.shape) for o in detector.session.get_outputs()]}")
    print(f"[OK] recognizer session providers: {rec_providers}")
    print(f"[OK] recognizer input: {[(i.name, i.shape) for i in embedder.session.get_inputs()]}")
    print(f"[OK] recognizer outputs: {[(o.name, o.shape) for o in embedder.session.get_outputs()]}")

    # Run real CPU inference on synthetic images
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(test_frame)
    print(f"[OK] detector CPU inference succeeded (detections on blank frame: {len(dets)})")

    aligned = np.zeros((112, 112, 3), dtype=np.uint8)
    emb = embedder.embed(aligned)
    norm = float(np.linalg.norm(emb))
    if emb.shape != (512,) or not np.isfinite(emb).all() or abs(norm - 1.0) > 1e-3:
        print(f"[FAIL] recognizer output invalid: shape={emb.shape}, norm={norm:.4f}")
        return 1
    print(f"[OK] recognizer CPU inference succeeded (shape={emb.shape}, norm={norm:.4f})")

    # Real video-frame smoke test
    video_path = Path(args.video) if args.video else next(iter(sorted((ROOT / "data").glob("*.mp4"))), None)
    if video_path and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[FAIL] could not open smoke-test video: {video_path}")
            return 1
        real_dets = []
        sampled_frame = None
        for _ in range(150):
            ok, frame = cap.read()
            if not ok:
                break
            sampled_frame = frame
            real_dets = detector.detect(frame)
            if real_dets:
                break
        cap.release()
        if sampled_frame is None:
            print(f"[FAIL] no frames decoded from {video_path}")
            return 1
        print(f"[OK] real-frame smoke test ({video_path.name}): {len(real_dets)} face(s) detected")
        if real_dets:
            d = real_dets[0]
            real_aligned = align_face(sampled_frame, d)
            real_emb = embedder.embed(real_aligned)
            real_norm = float(np.linalg.norm(real_emb))
            print(
                f"[OK] real-face embedding succeeded: bbox={d.bbox.astype(int).tolist()}, "
                f"score={d.score:.3f}, emb_shape={real_emb.shape}, norm={real_norm:.4f}"
            )
    else:
        print("[WARN] no .mp4 video found in data/ for real-frame smoke test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
