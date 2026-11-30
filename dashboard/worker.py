"""Background AI video processing worker for the KatoVision Streamlit UI.

Runs the exact existing vcount pipeline in a background thread with pause/resume/stop,
thread-safe annotated frame snapshots, and clean resource release.
"""
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import psutil

from vcount.ingest import prepare_uploaded_video
from vcount.models import load_models
from vcount.perf import PerformanceMonitor
from vcount.pipeline import Pipeline, Prefetcher, END
from vcount.source import open_source
from vcount.store import Store


def get_video_metadata(path: str) -> dict:
    """Inspect a video file using OpenCV without modifying it."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"ok": False, "fps": 0.0, "frames": 0, "width": 0, "height": 0, "duration_s": 0.0}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = (frames / fps) if (fps > 0 and frames > 0) else 0.0
    return {"ok": True, "fps": round(fps, 2), "frames": frames, "width": w, "height": h, "duration_s": round(dur, 2)}


def render_annotated_frame(frame: np.ndarray, tracks: list, max_width: int = 0, current_t: float | None = None) -> np.ndarray:
    """Draw real bounding boxes, Track IDs, and Visitor IDs on a frame copy.

    Skips stale coasting tracks (not seen in the latest cycle) so phantom boxes are never drawn.
    """
    h, w = frame.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        vis = cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        vis = frame.copy()

    vh, vw = vis.shape[:2]
    scale_t = max(0.5, min(0.85, vw / 1280.0))
    thickness = max(2, int(round(2 * scale_t)))

    for tr in tracks:
        if current_t is not None and (current_t - tr.last_t) > 0.2:
            continue  # do not draw stale coasting tracks on empty frames
        x1, y1, x2, y2 = [int(round(v * scale)) for v in tr.det.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(vw - 1, x2), min(vh - 1, y2)
        if tr.face_id is not None:
            color = (94, 197, 34)  # BGR for #22C55E (recognized)
            label = f"ID {tr.face_id} (T{tr.track_id})"
        else:
            color = (11, 158, 245)  # BGR for #F59E0B (scanning/unknown)
            label = f"T{tr.track_id}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale_t, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, ty1), (min(vw - 1, x1 + tw + 8), ty1 + th + 8), color, -1)
        cv2.putText(vis, label, (x1 + 4, ty1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale_t, (11, 18, 32), 2, cv2.LINE_AA)
    return vis


@dataclass
class WorkerSnapshot:
    status: str = "IDLE"  # IDLE, RUNNING, PAUSED, COMPLETED, STOPPED, ERROR
    error: str = ""
    source_type: str = "video"
    connection_status: str = "Disconnected"
    frames_processed: int = 0
    total_frames: int = 0
    video_time_s: float = 0.0
    source_fps: float = 0.0
    capture_fps: float = 0.0
    processing_fps: float = 0.0
    frame_age_ms: float = 0.0
    dropped_frames: int = 0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    cpu_pct: float = 0.0
    ram_mb: float = 0.0
    active_tracks: list[dict] = field(default_factory=list)
    total_faces_detected: int = 0
    latest_rgb: np.ndarray | None = None
    latest_jpeg: bytes | None = None
    annotated_video_path: str = ""
    stage_latency_ms: dict = field(default_factory=dict)


class AnalysisWorker:
    """Manages background video/webcam/RTSP inference using the unmodified vcount pipeline."""

    def __init__(self, source: str, config_path: Path, out_dir: Path, record_video: bool = False):
        self.source_str = source
        self.config_path = Path(config_path).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.record_video = record_video
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._lock = threading.Lock()
        self._snap = WorkerSnapshot(status="IDLE")
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._pause.clear()
        with self._lock:
            self._snap.status = "RUNNING"
            self._snap.error = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._pause.set()
        with self._lock:
            if self._snap.status == "RUNNING":
                self._snap.status = "PAUSED"

    def resume(self) -> None:
        self._pause.clear()
        with self._lock:
            if self._snap.status == "PAUSED":
                self._snap.status = "RUNNING"

    def stop(self) -> None:
        self._stop.set()
        self._pause.clear()
        if self._thread:
            self._thread.join(timeout=5)

    def snapshot(self) -> WorkerSnapshot:
        with self._lock:
            return WorkerSnapshot(
                status=self._snap.status,
                error=self._snap.error,
                source_type=self._snap.source_type,
                connection_status=self._snap.connection_status,
                frames_processed=self._snap.frames_processed,
                total_frames=self._snap.total_frames,
                video_time_s=self._snap.video_time_s,
                source_fps=self._snap.source_fps,
                capture_fps=self._snap.capture_fps,
                processing_fps=self._snap.processing_fps,
                frame_age_ms=self._snap.frame_age_ms,
                dropped_frames=self._snap.dropped_frames,
                p50_ms=self._snap.p50_ms,
                p95_ms=self._snap.p95_ms,
                cpu_pct=self._snap.cpu_pct,
                ram_mb=self._snap.ram_mb,
                active_tracks=list(self._snap.active_tracks),
                total_faces_detected=self._snap.total_faces_detected,
                latest_rgb=self._snap.latest_rgb,
                latest_jpeg=self._snap.latest_jpeg,
                annotated_video_path=self._snap.annotated_video_path,
                stage_latency_ms=dict(self._snap.stage_latency_ms),
            )

    def _run(self) -> None:
        is_rtsp = "://" in self.source_str
        is_cam = self.source_str.isdigit() or self.source_str.startswith("webcam:")
        is_file = not is_rtsp and not is_cam
        src_type = "rtsp" if is_rtsp else ("webcam" if is_cam else "video")

        usable_source = self.source_str
        temp_deriv: Path | None = None
        if is_file:
            usable_source, temp_deriv, err = prepare_uploaded_video(self.source_str, self.out_dir / "temp_ingest")
            if err:
                with self._lock:
                    self._snap.status = "ERROR"
                    self._snap.error = err
                    self._snap.source_type = src_type
                    self._snap.connection_status = "Failed"
                return

        meta = get_video_metadata(usable_source) if is_file else {"frames": 0, "fps": 0.0, "width": 0, "height": 0}
        with self._lock:
            self._snap.status = "RUNNING"
            self._snap.source_type = src_type
            self._snap.connection_status = "Connected"
            self._snap.total_frames = meta.get("frames", 0)
            self._snap.source_fps = meta.get("fps", 0.0)

        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        base = self.config_path.parent
        cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}

        store = Store(self.out_dir)
        detector, embedder = load_models(cfg)
        pipeline = Pipeline(cfg, detector, embedder, store)
        source = open_source(usable_source)
        frames = Prefetcher(source)
        monitor = PerformanceMonitor()
        proc = psutil.Process()

        writer = None
        annotated_path = ""
        out_w = min(960, meta["width"]) if meta.get("width", 0) > 0 else 0
        out_h = int(round(meta["height"] * (out_w / float(meta["width"])))) if out_w > 0 else 0
        if self.record_video and is_file and out_w > 0 and out_h > 0:
            annotated_file = self.out_dir / "annotated_output.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(annotated_file),
                fourcc,
                meta["fps"] if meta["fps"] > 0 else 25.0,
                (out_w, out_h),
            )
            annotated_path = str(annotated_file)

        ended = False
        seen_track_ids = set()
        last_preview_t = 0.0
        try:
            while not self._stop.is_set():
                if self._pause.is_set():
                    time.sleep(0.05)
                    continue
                item = frames.get(timeout=0.2)
                if item is END:
                    ended = True
                    break
                if item is None:
                    continue

                frame, video_t, read_t = item
                pipeline.process(frame, video_t, monitor=monitor)
                monitor.record_frame(read_t)

                for tr in pipeline.tracker.tracks:
                    seen_track_ids.add(tr.track_id)

                now_p = time.perf_counter()
                need_preview = (now_p - last_preview_t) >= 0.065
                preview_jpeg = None
                if writer is not None or need_preview:
                    annotated = render_annotated_frame(frame, pipeline.tracker.tracks, max_width=960, current_t=video_t)
                    if writer is not None:
                        writer.write(annotated)
                    if need_preview:
                        ok_enc, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok_enc:
                            preview_jpeg = buf.tobytes()
                        last_preview_t = now_p

                n_proc = len(monitor.latencies_ms)
                elapsed = max(time.perf_counter() - monitor.start_time, 1e-6)
                active_list = [
                    {
                        "track_id": tr.track_id,
                        "face_id": tr.face_id,
                        "first_seen": round(tr.first_t, 2),
                        "last_seen": round(tr.last_t, 2),
                        "score": round(float(tr.det.score), 2),
                        "status": "Recognized" if tr.face_id is not None else "Scanning",
                    }
                    for tr in pipeline.tracker.tracks
                    if (video_t - tr.last_t) <= 0.2
                ]
                with self._lock:
                    self._snap.frames_processed = n_proc
                    self._snap.video_time_s = round(video_t, 2)
                    self._snap.capture_fps = round(source.frames_read / elapsed, 2)
                    self._snap.processing_fps = round(n_proc / elapsed, 2)
                    self._snap.frame_age_ms = round((time.perf_counter() - read_t) * 1000.0, 1)
                    self._snap.dropped_frames = max(0, source.frames_read - n_proc)
                    self._snap.p50_ms = round(float(np.percentile(monitor.latencies_ms, 50)), 1)
                    self._snap.p95_ms = round(float(np.percentile(monitor.latencies_ms, 95)), 1)
                    self._snap.cpu_pct = round(psutil.cpu_percent(), 1)
                    self._snap.ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
                    self._snap.active_tracks = active_list
                    self._snap.total_faces_detected = len(seen_track_ids)
                    if preview_jpeg is not None:
                        self._snap.latest_jpeg = preview_jpeg
                    self._snap.annotated_video_path = annotated_path
        except Exception as err:
            with self._lock:
                self._snap.status = "ERROR"
                self._snap.error = str(err)
        finally:
            frames.close()
            source.close()
            if writer is not None:
                writer.release()
            if ended:
                pipeline.finish()
            metrics = monitor.summary(source.frames_read)
            store.close()
            if temp_deriv is not None and temp_deriv.exists():
                temp_deriv.unlink(missing_ok=True)
            tmp = self.out_dir / "metrics.json.tmp"
            tmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            os.replace(tmp, self.out_dir / "metrics.json")
            with self._lock:
                if self._snap.status not in ("ERROR",):
                    self._snap.status = "COMPLETED" if ended else "STOPPED"
                self._snap.connection_status = "Closed"
                self._snap.stage_latency_ms = metrics.get("stage_latency_ms", {})
