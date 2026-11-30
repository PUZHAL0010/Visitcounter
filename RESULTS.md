# RESULTS.md — KatoVision Performance & Evaluation Results

**Demo Video:** [KatoVision AI — Hackathon Demo (YouTube)](https://youtu.be/hfMyd8urK_w?si=WGQjJ-K2cqrMW392)

## 1. Frozen Benchmark Progression (`record_20250620_190324.mp4`, 1502 frames, 60.0 s @ 25.03 fps, CPU-Only)

Hardware: Windows, AMD Ryzen 7000 Series (16 logical cores), 24 GB RAM, `CPUExecutionProvider`.

| Metric | Run 1 (`PREFETCH=48`) | Run 2 (`PREFETCH=8`) | Run 3 (`det_conf=0.55`) | Run 4 (Regression) | Frozen Final (`v1.0.0`) | **Release Candidate (`40.43 fps`)** |
|---|---|---|---|---|---|---|
| **Processing FPS** | `29.82 fps` | `29.90 fps` | `34.68 fps` | `29.30 fps` | `33.08 fps` (`1.32x` RT) | **`40.43 fps` (`1.62x` RT)** |
| **First → Last Tenth** | `28.38 → 28.61` (`+1%`) | `27.70 → 28.57` (`+3%`) | `33.43 → 35.70` (`+6.8%`) | `35.85 → 18.51` (`-48%`) | `34.65 → 33.48` (`-3%`) | **`40.67 → 39.42` (`-3%`)** |
| **Latency p50** | `1731.9 ms` | `316.8 ms` | `280.7 ms` | `295.8 ms` | `281.0 ms` | **`238.8 ms`** |
| **Latency p95** | `2112.9 ms` | `437.4 ms` | `384.8 ms` | `566.3 ms` | `487.3 ms` | **`278.0 ms`** |
| **Latency worst** | `2452.7 ms` | `657.3 ms` | `559.4 ms` | `1071.6 ms` | `590.2 ms` | **`293.1 ms`** |
| **CPU time** | `238.6 CPU-s` | `239.8 CPU-s` | `214.9 CPU-s` | `245.1 CPU-s` | `219.0 CPU-s` | **`190.1 CPU-s` (`5.01` cores, `31.3%` load)** |
| **Peak RAM / Growth** | `943 MB` / `+0.2 MB` | `479 MB` / `+0.2 MB` | `476 MB` / `+0.3 MB` | `475 MB` / `+0.2 MB` | `473 MB` / `+0.2 MB` | **`477 MB` / `+1.5 MB` (`+3.5 MB/min`)** |
| **Output & Kill Test** | **PASS** (`7` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** | **PASS** (`7` ev, `3` vis, `faces_table: 3`) |

## 2. 4K Profiling (`video_sample1.mp4`, 3840×2160 @ 29.97 fps, 120 frames)

- **`scripts/profile_4k.py` (with 4K `mp4v` encoding):** `11.92 fps`
  - `annotate_and_encode_ms`: `53.04 ms` | `yolo_detect_ms`: `32.75 ms` | `decode_ms`: `12.42 ms` | `align_quality_ms`: `2.98 ms` | `arcface_embed_ms`: `0.86 ms` | `tracker_ms`: `0.18 ms`
- **Dashboard (`dashboard/worker.py`):** Preview is downscaled to `<=960px` JPEG and MP4 recording is opt-in, avoiding the `53.04 ms` 4K encoding overhead during live viewing.

## 3. Release Candidate (`40.43 fps`) Audit & Validation Status

- **Scorecard (`out/scorecard.json`):** `40.43 fps` (`1.62x` real-time), `1502/1502` frames processed in `37.95 s` wall time (`40.67 → 39.42 fps`, `3%` degradation), `p50=238.8 ms`, `p95=278.0 ms`, `max=293.1 ms`, `477 MB` peak RAM (`+1.5 MB` growth), `5.01` avg CPU cores (`31.3%` machine load), `output_check.passed: true`.
- **7-Event Audit (`out/events.jsonl`):** `eval.py --kill-after 3` killed `run.py` right after `face_id=1` committed its `entry` at `video_time_s=8.31`, then reran into the same `--out` directory (`kill_test: "killed right after a database write; output checked, then rerun into the same --out"`). That expected open-at-kill replay accounts for the 7th event (`face_id=1` entry at `8.31 s` twice, `face_id=2` entry `8.07 s`, `face_id=1` exit `14.38 s`, `face_id=2` exit `15.02 s`, `face_id=3` entry `41.46 s`, `face_id=3` exit `49.45 s`), yielding `3` unique visitors (`faces_table: 3`).
- **Model Compliance (`CPUExecutionProvider`):**
  - `yolov8n-face.original.onnx` SHA-256: `d22820ff253677420e56562f8351955f741bfed7ab4960cf74aed543f52afeb5`
  - `yolov8n-face.onnx` (derived) SHA-256: `8978e3cf846390a3c00c95a2b5138498b24f9bb274b19f754e0be69f5ad25e1b`
  - `w600k_mbf.onnx` SHA-256: `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`
- **Automated Tests & Pending Long-Duration Runs:**
  - `python -m pytest -v`: `26/26` passed.
  - `python scripts/verify_models.py --config config.json`: PASS (`CPUExecutionProvider`).
  - `python scripts/verify_dataset.py --dir data`: PASS (`23/23` videos decoded).
 