# RESULTS.md — KatoVision Performance & Evaluation Results

## 1. Frozen Benchmark Progression (`record_20250620_190324.mp4`, 1502 frames, 60.0 s @ 25.03 fps, CPU-Only)

Hardware: Windows, AMD Ryzen 7000 Series (16 logical cores), 24 GB RAM, `CPUExecutionProvider`.

| Metric | Run 1 (`PREFETCH=48`) | Run 2 (`PREFETCH=8`) | Run 3 (`det_conf=0.55`) | Run 4 (Regression) | **Frozen Final (`v1.0.0`)** |
|---|---|---|---|---|---|
| **Processing FPS** | `29.82 fps` | `29.90 fps` | `34.68 fps` | `29.30 fps` | **`33.08 fps` (`1.32x` RT)** |
| **First → Last Tenth** | `28.38 → 28.61` (`+1%`) | `27.70 → 28.57` (`+3%`) | `33.43 → 35.70` (`+6.8%`) | `35.85 → 18.51` (`-48%`) | **`34.65 → 33.48` (`-3%`)** |
| **Latency p50** | `1731.9 ms` | `316.8 ms` | `280.7 ms` | `295.8 ms` | **`281.0 ms`** |
| **Latency p95** | `2112.9 ms` | `437.4 ms` | `384.8 ms` | `566.3 ms` | **`487.3 ms`** |
| **Latency worst** | `2452.7 ms` | `657.3 ms` | `559.4 ms` | `1071.6 ms` | **`590.2 ms`** |
| **CPU time** | `238.6 CPU-s` | `239.8 CPU-s` | `214.9 CPU-s` | `245.1 CPU-s` | **`219.0 CPU-s`** |
| **Peak RAM / Growth** | `943 MB` / `+0.2 MB` | `479 MB` / `+0.2 MB` | `476 MB` / `+0.3 MB` | `475 MB` / `+0.2 MB` | **`473 MB` / `+0.2 MB`** |
| **Output & Kill Test** | **PASS** (`7` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** (`6` ev, `3` vis) | **PASS** |

## 2. 4K Profiling (`video_sample1.mp4`, 3840×2160 @ 29.97 fps, 120 frames)

- **`scripts/profile_4k.py` (with 4K `mp4v` encoding):** `11.92 fps`
  - `annotate_and_encode_ms`: `53.04 ms` | `yolo_detect_ms`: `32.75 ms` | `decode_ms`: `12.42 ms` | `align_quality_ms`: `2.98 ms` | `arcface_embed_ms`: `0.86 ms` | `tracker_ms`: `0.18 ms`
- **Dashboard (`dashboard/worker.py`):** Preview is downscaled to `<=960px` JPEG and MP4 recording is opt-in, avoiding the `53.04 ms` 4K encoding overhead during live viewing.
