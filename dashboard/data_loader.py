"""Read-only data loader for KatoVision dashboard (SQLite, JSONL, metrics.json, config.json)."""
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse


def load_json_safe(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def load_events_from_db(out: Path) -> tuple[int, list[dict]]:
    db_path = out / "visitors.db"
    if not db_path.exists():
        return 0, []
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        visitors = int(conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
        rows = conn.execute(
            "SELECT id, face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
            "FROM events ORDER BY id DESC"
        ).fetchall()
        events = [
            {
                "id": r[0],
                "face_id": r[1],
                "event": r[2],
                "video_time_s": r[3],
                "bbox": [r[4], r[5], r[6], r[7]],
                "crop": r[8],
                "created_at": r[9],
            }
            for r in rows
        ]
        return visitors, events
    finally:
        conn.close()


def mask_rtsp_credentials(url: str) -> str:
    """Mask userinfo in rtsp:// URLs so credentials are never exposed in the UI."""
    if "://" not in url:
        return url
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        return parsed._replace(netloc=f"***:***@{host}{port}").geturl()
    return url
