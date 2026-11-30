# MODEL_DETAILS.md — KatoVision AI Models & Provenance

## 1. Verified Model Inventory

| Component | Path | Size | SHA-256 | Provider |
|---|---|---|---|---|
| Original YOLO Detector (preserved backup) | `models/yolov8n-face.original.onnx` | — | `d22820ff253677420e56562f8351955f741bfed7ab4960cf74aed543f52afeb5` | — |
| Derived Dynamic YOLO Detector | `models/yolov8n-face.onnx` | 11.77 MB | `8978e3cf846390a3c00c95a2b5138498b24f9bb274b19f754e0be69f5ad25e1b` | `CPUExecutionProvider` |
| ArcFace MobileFaceNet Recogniser | `models/w600k_mbf.onnx` | 12.99 MB | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` | `CPUExecutionProvider` |

- **Official `buffalo_s.zip` SHA-256:** `d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e`
- **Pinned sources:** `scripts/download_models.py` (uses strict `ssl.create_default_context()` with TLS 1.2 / `curl.exe` / exact-commit mirror fallback).

## 2. Tensor Specifications (Verified via `scripts/verify_models.py`)

- **Detector (`models/yolov8n-face.onnx`):**
  - Input: `('images', [1, 3, 'height', 'width'])` (RGB, `[0, 1]`, letterboxed to `640x640`)
  - Outputs: `output0` (`[1, 80, h, w]`), `389` (`[1, 80, h, w]`), `397` (`[1, 80, h, w]`)
- **Recogniser (`models/w600k_mbf.onnx`):**
  - Input: `('input.1', ['None', 3, 112, 112])` (RGB, `(x - 127.5) / 127.5`)
  - Output: `516` (`[1, 512]`, L2-normalised unit vector)

## 3. ONNX Runtime Configuration (`vcount/models.py`)

- `CPUExecutionProvider`
- `ORT_SEQUENTIAL` execution mode, `inter_op_num_threads = 1`, `ORT_ENABLE_ALL` graph optimisations
- `intra_op_num_threads = num_threads` (when `num_threads == 0`, capped at `min(os.cpu_count() or 4, 4)` to avoid thread oversubscription)
