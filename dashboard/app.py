"""KatoVision — Full-Screen Real-Time AI Video Visitor Intelligence Interface.

Run separately from eval.py / run.py:
    streamlit run dashboard.py -- --out out/ --config config.json
"""
import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = Path(__file__).resolve().parent
for p in (str(DASHBOARD_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import psutil
import streamlit as st

from data_loader import load_events_from_db, load_json_safe, mask_rtsp_credentials
from theme import apply_theme
from worker import AnalysisWorker, get_video_metadata


def _safe_source_display(source: str | None) -> str:
    if not source:
        return "None selected"
    if "://" in source:
        return mask_rtsp_credentials(source)
    if source.isdigit():
        return f"Webcam Device #{source}"
    return Path(source).name


def _tail_log(out: Path, lines: int = 25) -> str:
    log_path = out / "events.log"
    if not log_path.exists():
        return "No events.log entries yet."
    content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:]) if content else "events.log is empty."


def _events_csv(events: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["id", "face_id", "event", "video_time_s", "bbox", "crop", "created_at"])
    writer.writeheader()
    writer.writerows(events)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="config.json")
    args, _ = ap.parse_known_args()
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    cfg_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)

    st.set_page_config(page_title="KatoVision — AI Visitor Intelligence", layout="wide")

    # Sidebar: Input Source, Accessibility & Settings
    with st.sidebar:
        st.title("KatoVision AI")
        st.caption("CPU-Optimised Visitor Intelligence")
        mode = st.radio(
            "Input Mode",
            ["Video File", "Upload Video", "Webcam", "RTSP Stream"],
            help="Select recorded video, uploaded file, local webcam, or live RTSP stream.",
        )

        source = None
        meta = None
        if mode == "Video File":
            data_dir = ROOT / "data"
            videos = sorted(
                p.name for p in data_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
            ) if data_dir.exists() else []
            if videos:
                chosen = st.selectbox("Select Dataset Video", videos)
                source = str(data_dir / chosen)
                meta = get_video_metadata(source)
            else:
                st.warning("No videos found in data/.")
        elif mode == "Upload Video":
            uploaded = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None:
                safe_name = Path(uploaded.name).name
                upload_dir = out / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                target = upload_dir / safe_name
                if not target.exists() or target.stat().st_size != uploaded.size:
                    target.write_bytes(uploaded.getbuffer())
                source = str(target)
                meta = get_video_metadata(source)
        elif mode == "Webcam":
            cam_idx = st.number_input("Camera Index", min_value=0, max_value=10, value=0, step=1)
            source = str(int(cam_idx))
        else:
            rtsp_url = st.text_input("RTSP URL", placeholder="rtsp://user:pass@ip:554/stream")
            if rtsp_url.strip():
                source = rtsp_url.strip()

        if meta and meta.get("ok"):
            st.markdown("---")
            st.subheader("Video Metadata")
            st.text(f"Resolution: {meta['width']}x{meta['height']}")
            st.text(f"Source FPS: {meta['fps']}")
            st.text(f"Frames:     {meta['frames']}")
            st.text(f"Duration:   {meta['duration_s']} s")

        st.markdown("---")
        record_mp4 = st.checkbox("Record Annotated MP4 (slower)", value=False)
        high_contrast = st.checkbox("High-Contrast Mode", value=False, help="Increase contrast and focus outlines.")
        reduced_motion = st.checkbox("Reduced Motion", value=False, help="Disable CSS transitions and animations.")
        show_settings = st.toggle("Show Configuration", value=False)
        if show_settings:
            cfg = load_json_safe(cfg_path)
            st.json(cfg)

    apply_theme(high_contrast=high_contrast, reduced_motion=reduced_motion)

    # Worker state
    worker: AnalysisWorker | None = st.session_state.get("worker")
    snap = worker.snapshot() if worker else None
    status = snap.status if snap else "IDLE"

    # Top Header
    badge_cls = "kato-badge-ok" if status in ("RUNNING", "COMPLETED") else "kato-badge-warn"
    st.markdown(
        f"""
        <div class="kato-header">
            <div>
                <strong style="font-size:1.25rem;">KatoVision</strong>
                <span style="color:#94A3B8; margin-left:10px;">Real-Time AI Visitor Intelligence</span>
                <span style="color:#60A5FA; margin-left:16px;">Source: {_safe_source_display(source)}</span>
            </div>
            <div><span class="{badge_cls}">{status}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    now_ui = time.monotonic()
    last_db_t = st.session_state.get("_last_db_t", 0.0)
    if status != "RUNNING" or (now_ui - last_db_t) >= 0.8 or "_cached_db" not in st.session_state:
        visitors, events = load_events_from_db(out)
        metrics_file = load_json_safe(out / "metrics.json")
        st.session_state["_cached_db"] = (visitors, events, metrics_file)
        st.session_state["_last_db_t"] = now_ui
    else:
        visitors, events, metrics_file = st.session_state["_cached_db"]
    entries = sum(1 for e in events if e["event"] == "entry")
    exits = sum(1 for e in events if e["event"] == "exit")

    proc_fps = snap.processing_fps if (snap and snap.processing_fps > 0) else metrics_file.get("fps", 0.0)
    total_frames = snap.total_frames if (snap and snap.total_frames > 0) else (meta["frames"] if meta else 0)
    done_frames = snap.frames_processed if snap else metrics_file.get("frames_processed", 0)
    progress = min(1.0, done_frames / total_frames) if total_frames > 0 else 0.0

    # Top KPI Strip (5 clean, non-redundant KPIs)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Unique Visitors", visitors)
    k2.metric("Active Tracks", len(snap.active_tracks) if snap else 0)
    k3.metric("Entries", entries)
    k4.metric("Exits", exits)
    k5.metric("Processing FPS", f"{proc_fps} ({progress * 100:.0f}%)" if total_frames > 0 else proc_fps)

    # Main Workspace: 70% Center Video + 30% Right Visitor Intelligence Panel
    col_video, col_intel = st.columns([7, 3], gap="medium")

    with col_video:
        c_start, c_pause, c_stop, c_restart, c_snap = st.columns(5)
        is_running = status == "RUNNING"
        is_paused = status == "PAUSED"

        if c_start.button("START", type="primary", disabled=is_running or is_paused or not source, use_container_width=True, help="Start AI analysis on selected source"):
            if worker:
                worker.stop()
            w = AnalysisWorker(source, cfg_path, out, record_video=record_mp4)
            st.session_state["worker"] = w
            w.start()
            st.rerun()

        if is_paused:
            if c_pause.button("RESUME", use_container_width=True):
                worker.resume()
                st.rerun()
        else:
            if c_pause.button("PAUSE", disabled=not is_running, use_container_width=True):
                worker.pause()
                st.rerun()

        if c_stop.button("STOP", disabled=not (is_running or is_paused), use_container_width=True):
            worker.stop()
            st.rerun()

        if c_restart.button("RESTART", disabled=not source, use_container_width=True):
            if worker:
                worker.stop()
            w = AnalysisWorker(source, cfg_path, out, record_video=record_mp4)
            st.session_state["worker"] = w
            w.start()
            st.rerun()

        if c_snap.button("SNAPSHOT", disabled=not (snap and snap.latest_jpeg), use_container_width=True, help="Save current annotated frame"):
            snap_dir = out / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / f"snapshot_{int(time.time())}.jpg"
            snap_file.write_bytes(snap.latest_jpeg)
            st.toast(f"Saved snapshot: {snap_file.name}")

        if snap and snap.error:
            st.error(f"Processing error: {snap.error}")

        # Large Central Video Player (fast JPEG bytes for smooth live playback)
        if snap and snap.latest_jpeg is not None and status in ("RUNNING", "PAUSED", "STOPPED"):
            st.image(
                snap.latest_jpeg,
                use_container_width=True,
                caption=f"Live AI Analysis • t={snap.video_time_s:.2f}s • {snap.frames_processed} frames • {snap.processing_fps} fps",
            )
        elif snap and snap.latest_rgb is not None and status in ("RUNNING", "PAUSED", "STOPPED"):
            st.image(snap.latest_rgb, use_container_width=True)
        elif status == "COMPLETED" and snap and snap.annotated_video_path and Path(snap.annotated_video_path).exists():
            st.success("AI Analysis Completed")
            st.video(snap.annotated_video_path)
        elif source and mode in ("Video File", "Upload Video") and Path(source).exists():
            st.caption("Preview mode — click **START** above to run AI face detection and visitor tracking.")
            st.video(source)
        else:
            st.info("Select or upload a video, webcam, or RTSP stream in the sidebar, then press START AI ANALYSIS.")

        if total_frames > 0:
            st.progress(progress, text=f"Frame {done_frames} / {total_frames} ({snap.video_time_s if snap else 0:.2f}s)")

    with col_intel:
        st.subheader("Visitor Intelligence")
        active_tracks = snap.active_tracks if snap else []
        rec_count = sum(1 for t in active_tracks if t["face_id"] is not None)
        unk_count = len(active_tracks) - rec_count
        st.caption(f"Recognized active: {rec_count} | Scanning/Unknown: {unk_count}")

        if active_tracks:
            st.dataframe(active_tracks, use_container_width=True, hide_index=True)
        else:
            st.caption("No active tracks in current frame.")

        st.markdown("**Recent Face Crops**")
        crop_filter = st.selectbox("Filter Crops", ["All", "entry", "exit"], label_visibility="collapsed")
        filtered_events = [e for e in events if crop_filter == "All" or e["event"] == crop_filter]
        crop_cols = st.columns(3)
        shown = 0
        preview_choices = []
        for e in filtered_events[:9]:
            p = out / e["crop"]
            if p.exists():
                cap_txt = f"ID {e['face_id']} • {e['event']} @ {e['video_time_s']}s"
                crop_cols[shown % 3].image(str(p), caption=cap_txt, use_container_width=True)
                preview_choices.append((cap_txt, str(p), e))
                shown += 1
        if preview_choices:
            sel = st.selectbox("Inspect Crop", [c[0] for c in preview_choices])
            for cap_txt, p_str, ev_obj in preview_choices:
                if cap_txt == sel:
                    st.image(p_str, width=180, caption=f"bbox={ev_obj['bbox']} | {ev_obj['crop']}")
                    break

    # Bottom Expandable Panel: Event Timeline, Logs & Performance (collapsed by default)
    with st.expander("Event Timeline, Logs & System Performance", expanded=False):
        tab_ev, tab_perf, tab_log = st.tabs(["Event History", "Performance Metrics", "events.log"])
        with tab_ev:
            if events:
                fc1, fc2 = st.columns(2)
                ev_type = fc1.selectbox("Event Type", ["All", "entry", "exit"], key="tbl_ev_type")
                ev_vid = fc2.text_input("Filter Visitor ID", "", key="tbl_ev_vid")
                filtered = [
                    e for e in events
                    if (ev_type == "All" or e["event"] == ev_type)
                    and (not ev_vid.strip().isdigit() or e["face_id"] == int(ev_vid.strip()))
                ]
                st.dataframe(filtered[:50], use_container_width=True, hide_index=True)
                dl1, dl2 = st.columns(2)
                dl1.download_button("Download Event CSV", data=_events_csv(filtered), file_name="katovision_events.csv", mime="text/csv")
                jsonl_path = out / "events.jsonl"
                if jsonl_path.exists():
                    dl2.download_button("Download events.jsonl", data=jsonl_path.read_text(encoding="utf-8"), file_name="events.jsonl", mime="application/json")
            else:
                st.info("No events recorded yet.")
        with tab_perf:
            p1, p2, p3, p4, p5, p6 = st.columns(6)
            p1.metric("Capture FPS", snap.capture_fps if snap else 0.0)
            p2.metric("Inference FPS", proc_fps)
            p3.metric("Frame Age (ms)", snap.frame_age_ms if snap else 0.0)
            p4.metric("Dropped Frames", snap.dropped_frames if snap else 0)
            p5.metric("CPU Usage", f"{snap.cpu_pct if snap else psutil.cpu_percent():.1f}%")
            p6.metric("RAM (MB)", snap.ram_mb if snap else round(psutil.Process().memory_info().rss / (1024 * 1024), 1))
            stages = (snap.stage_latency_ms if snap and snap.stage_latency_ms else metrics_file.get("stage_latency_ms"))
            if stages:
                st.bar_chart(stages)
            if metrics_file:
                st.download_button("Download metrics.json", data=json.dumps(metrics_file, indent=2), file_name="metrics.json", mime="application/json")
        with tab_log:
            st.code(_tail_log(out), language="text")

    if status == "RUNNING":
        time.sleep(0.12)
        st.rerun()


if __name__ == "__main__":
    main()
