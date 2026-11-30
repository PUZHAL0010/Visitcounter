# DEPLOYMENT.md — KatoVision CPU Setup & Execution

## 1. Environment & Dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 2. Model Setup & Verification

```powershell
python scripts/download_models.py
python scripts/verify_models.py --config config.json
```

## 3. CPU-Only Execution

```powershell
# Recorded video
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/

# Live webcam
python run.py --source 0 --config config.json --out out_cam/

# Live RTSP stream
python run.py --source rtsp://user:pass@ip:554/stream --config config.json --out out_rtsp/
```

## 4. Evaluation & Full Validation

```powershell
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --kill-after 3
python scripts/run_final_validation.py
```

## 5. Optional Dashboard

```powershell
pip install streamlit
streamlit run dashboard.py -- --out out/ --config config.json
```
