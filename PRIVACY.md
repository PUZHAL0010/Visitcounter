# PRIVACY.md — KatoVision Security & Biometric Privacy Notice

## Biometric Data Sensitivity

KatoVision processes facial images, cropped face JPEGs (`logs/entries/`, `logs/exits/`), and 512-dimensional ArcFace embeddings stored in `visitors.db`. Facial images and embeddings are sensitive biometric data.

## Security Controls Implemented

- **RTSP Credential Masking:** `dashboard/data_loader.py` (`mask_rtsp_credentials`) strips usernames and passwords before displaying stream URLs in the UI.
- **Environment-Based Secrets:** Use `.env` (see `.env.example`) for any camera credentials rather than hardcoding them in `config.json`.
- **No Sensitive Data in `config.json`:** `config.json` stores only model paths and numerical thresholds.
- **Read-Only Dashboard Queries:** `dashboard/data_loader.py` opens `visitors.db` in SQLite read-only mode (`?mode=ro`).

## Data Retention & Deletion

To purge all stored biometric data, crops, and logs from a run directory:
1. Stop any active `run.py` / dashboard process.
2. Delete `out/visitors.db*`, `out/events.jsonl`, `out/events.log`, and `out/logs/`.

Only deploy KatoVision where proper authorization, notice, and legal basis exist.
