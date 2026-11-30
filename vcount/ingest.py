"""Uploaded video inspection (FFprobe/OpenCV) and safe compatible transcoding (FFmpeg)."""
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2

SUPPORTED_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


@dataclass
class VideoProbe:
    ok: bool
    path: str
    codec: str = "unknown"
    pix_fmt: str = "unknown"
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    duration_s: float = 0.0
    error: str = ""


def probe_video(path: str | Path) -> VideoProbe:
    """Inspect video metadata using ffprobe when available, plus OpenCV readability check."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return VideoProbe(ok=False, path=str(p), error=f"File not found: {p.name}")
    if p.stat().st_size == 0:
        return VideoProbe(ok=False, path=str(p), error=f"Empty file (0 bytes): {p.name}")

    codec, pix_fmt = "unknown", "unknown"
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            res = subprocess.run(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration",
                    "-of", "json", str(p),
                ],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                streams = json.loads(res.stdout).get("streams", [])
                if streams:
                    s = streams[0]
                    codec = s.get("codec_name", "unknown")
                    pix_fmt = s.get("pix_fmt", "unknown")
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return VideoProbe(ok=False, path=str(p), codec=codec, pix_fmt=pix_fmt, error="OpenCV cannot open video")
    ok, _ = cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if not ok or w <= 0 or h <= 0:
        return VideoProbe(
            ok=False, path=str(p), codec=codec, pix_fmt=pix_fmt,
            width=w, height=h, fps=round(fps, 2), frames=frames,
            error="Video opened but first frame could not be decoded",
        )
    dur = (frames / fps) if (fps > 0 and frames > 0) else 0.0
    return VideoProbe(
        ok=True, path=str(p), codec=codec, pix_fmt=pix_fmt,
        width=w, height=h, fps=round(fps, 2), frames=frames, duration_s=round(dur, 2),
    )


def prepare_uploaded_video(path: str | Path, temp_dir: str | Path) -> tuple[str, Path | None, str]:
    """Return (usable_path, temp_derivative_to_cleanup, error_msg).

    Never re-encodes a video that OpenCV already decodes cleanly.
    """
    info = probe_video(path)
    if info.ok:
        return str(path), None, ""

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return "", None, f"{info.error}. Install ffmpeg on PATH to transcode incompatible uploads."

    out_dir = Path(temp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{Path(path).stem}_compat.mp4"
    cmd = [
        ffmpeg, "-v", "error", "-y", "-i", str(path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if res.returncode != 0 or not dst.exists():
        return "", None, f"FFmpeg transcode failed: {res.stderr.strip() or info.error}"

    check = probe_video(dst)
    if not check.ok:
        dst.unlink(missing_ok=True)
        return "", None, f"Transcoded video still unreadable: {check.error}"
    return str(dst), dst, ""
