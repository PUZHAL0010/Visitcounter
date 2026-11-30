# IMPLEMENTATION_PLAN.md — KatoVision Phased Plan

1. **Phase 1 — Repository Audit & Architecture**: Inspect all files, document bottlenecks (`docs/`).
2. **Phase 2 — Baseline Verification**: Record untouched baseline via `eval.py --save-baseline`.
3. **Phase 3 — Core Pipeline Optimisation**: Reuse YOLO ONNX session, pre-allocate buffers, cap CPU thread oversubscription, gate `save_frame`, smart mirror fallback.
4. **Phase 4 — Identity & Tracking Correctness**: Fix `Gallery` unbounded list bug, incremental matrix updates, track-based re-ID caching (`VisitorIdentityManager`).
5. **Phase 5 — Reliable Database & Event Persistence**: Split `DatabaseManager` (WAL + indexes), `FileLoggingManager` (atomic crop writes), `RecoveryManager`, and `Store` facade.
6. **Phase 6 — Automated Tests & Crash Recovery**: Modular `tests/` suite covering detection, recognition, tracking, identity, events, storage, recovery, pipeline, and evaluation compatibility.
7. **Phase 7 — White-and-Blue Dashboard**: Optional read-only Streamlit UI (`dashboard/`) with 7 pages.
8. **Phase 8 — Final CPU Benchmarking**: Run `eval.py --baseline baseline.json` and populate `RESULTS.md`.
9. **Phase 9 — Documentation & Submission**: Complete `README.md`, sample outputs, and verification.
