"""Run all KatoVision acceptance checks sequentially in one reproducible command.

Usage:
    python scripts/run_final_validation.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, cmd: list[str]) -> int:
    print(f"\n=== {label} ===")
    print("+", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT)
    print(f"-> exit code: {res.returncode}")
    return res.returncode


def main() -> int:
    steps = [
        ("1. Verify Models (SHA-256 & CPU inference)", [sys.executable, "scripts/verify_models.py", "--config", "config.json"]),
        ("2. Verify Dataset (OpenCV decode)", [sys.executable, "scripts/verify_dataset.py", "--dir", "data"]),
        ("3. Automated Test Suite (pytest)", [sys.executable, "-m", "pytest", "-v"]),
        (
            "4. CPU Evaluator + Crash Recovery",
            [
                sys.executable,
                "eval.py",
                "--source",
                "data/record_20250620_190324.mp4",
                "--config",
                "config.json",
                "--out",
                "out/",
                "--kill-after",
                "3",
            ],
        ),
    ]
    for label, cmd in steps:
        rc = run_step(label, cmd)
        if rc != 0:
            print(f"\nVALIDATION FAILED at: {label}")
            return rc
    print("\nALL FINAL VALIDATION STEPS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
