"""Launcher for the optional KatoVision Streamlit dashboard."""
import importlib.util
from pathlib import Path

_APP_PATH = Path(__file__).resolve().parent / "dashboard" / "app.py"
_SPEC = importlib.util.spec_from_file_location("katovision_dashboard_app", _APP_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

if __name__ == "__main__":
    _MOD.main()
