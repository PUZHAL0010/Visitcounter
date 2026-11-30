"""Verify that all video recordings in a dataset directory can be opened and decoded by OpenCV.

Usage:
    python scripts/verify_dataset.py --dir data
"""
import argparse
import sys
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".m4v"}


def verify_directory(dataset_dir: Path) -> int:
    if not dataset_dir.exists():
        print(f"ERROR: directory does not exist: {dataset_dir}")
        return 1

    files = sorted(p for p in dataset_dir.iterdir() if p.is_file())
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTS]
    others = [p for p in files if p.suffix.lower() not in VIDEO_EXTS]

    print(f"Dataset directory: {dataset_dir.resolve()}")
    print(f"Videos discovered: {len(videos)}")
    if others:
        print("Non-video files discovered:")
        for p in others:
            print(f"  - {p.name}")
    else:
        print("Ground-truth / metadata files discovered: none")

    failures = 0
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            print(f"  [FAIL] {v.name}: cannot open")
            failures += 1
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        cap.release()
        if not ok:
            print(f"  [FAIL] {v.name}: opened but failed to decode first frame")
            failures += 1
        else:
            print(f"  [OK]   {v.name}: {w}x{h} @ {fps:.2f} fps, {frames} frames")

    return 1 if (failures or not videos) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data", help="dataset directory to verify")
    args = ap.parse_args()
    return verify_directory(Path(args.dir))


if __name__ == "__main__":
    sys.exit(main())
