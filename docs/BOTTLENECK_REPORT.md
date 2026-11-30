# BOTTLENECK_REPORT.md — Identified Bottlenecks & Fixes

| # | Severity | Original Bottleneck | Location | Resolution |
|---|---|---|---|---|
| 1 | CRITICAL | `ort.InferenceSession` recreated inside `Detector.detect()` on every frame | `vcount/detector.py` | Create session once in `load_models()` / `Detector.__init__()` and reuse `self.session` |
| 2 | HIGH | Full-frame PNG written for every entry/exit event (`save_frame()`) | `vcount/pipeline.py`, `vcount/store.py` | Disabled by default (`save_full_frames=False`); JPEG crops remain always enabled |
| 3 | HIGH | Mirror-image fallback detection ran on every empty frame | `vcount/pipeline.py` | Run immediately only if active tracks exist, else every `mirror_fallback_interval` cycles |
| 4 | HIGH | ArcFace embedding ran on every tracked face on every detection frame | `vcount/pipeline.py` | Track-based re-ID interval (`reid_interval_s=0.5s`) via `VisitorIdentityManager` |
| 5 | MEDIUM | `Gallery.add()` leaked embeddings (`lst = lst[:1] + lst[2:]` never assigned back) & rebuilt full matrix | `vcount/recognition.py` | Assign `self.embs[face_id] = lst[:1] + lst[2:]` and append matrix rows incrementally |
| 6 | MEDIUM | Thread oversubscription (`ORT_PARALLEL` with `inter_op=cpu_count`) | `vcount/models.py` | `ORT_SEQUENTIAL`, `inter_op=1`, `ORT_ENABLE_ALL`, capped default threads |
| 7 | MEDIUM | Per-frame `canvas` and `np.arange` allocations in `Detector` | `vcount/detector.py` | Pre-allocated `self._canvas` and `self._dfl_bins` |
| 8 | RELIABILITY | Crop JPEG written after DB commit (risk of dangling DB row on `SIGKILL`) | `vcount/store.py` | Write crop atomically (`*.tmp.jpg` → `os.replace`) before DB commit |
