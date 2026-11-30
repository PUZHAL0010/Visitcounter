"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time

import numpy as np

from .detector import Detection
from .identity import VisitorIdentityManager
from .perf import PerformanceMonitor, fps_by_tenth
from .recognition import Gallery
from .source import LiveSource
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.save_full_frames = bool(cfg.get("save_full_frames", False))
        self.mirror_fallback_interval = max(1, int(cfg.get("mirror_fallback_interval", 3)))
        self.max_embeds_per_frame = max(1, int(cfg.get("max_embeds_per_frame", 3)))
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.identity = VisitorIdentityManager(
            embedder,
            self.gallery,
            store,
            self.registration_min_quality,
            reid_interval_s=float(cfg.get("reid_interval_s", 0.5)),
        )
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        self._empty_det_streak = 0
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def process(self, frame, t, monitor=None):
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip:
            return  # detection runs on every `detection_frame_skip`-th frame

        t0 = time.perf_counter()
        dets = self.detector.detect(frame)
        if not dets:
            self._empty_det_streak += 1
            if self._empty_det_streak % self.mirror_fallback_interval == 1:
                dets = unmirror(self.detector.detect(frame, mirror=True), frame.shape[1])
        if dets:
            self._empty_det_streak = 0
        dets = [d for d in dets if d.size >= self.min_face_px]
        t1 = time.perf_counter()

        matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)
        t2 = time.perf_counter()

        rec_s = 0.0
        persist_s = 0.0
        embeds_this_frame = 0
        # Prioritize unidentified tracks so new visitors register fast without stalling a single frame.
        tracks_ordered = sorted(matched + new, key=lambda tr: (tr.face_id is not None, -tr.det.score))
        for tr in tracks_ordered:
            if embeds_this_frame < self.max_embeds_per_frame and self.identity.should_recognise(tr, t):
                rt0 = time.perf_counter()
                active_ids = {
                    other.face_id
                    for other in self.tracker.tracks
                    if other is not tr and other.face_id is not None and (t - other.last_t) <= 0.15
                }
                if self.identity.recognise_or_register(tr, frame, t, crop_face, active_face_ids=active_ids):
                    embeds_this_frame += 1
                rec_s += time.perf_counter() - rt0
            if tr.face_id is None:
                continue
            pt0 = time.perf_counter()
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                if self.save_full_frames:
                    self.store.save_frame(frame, ev)
            persist_s += time.perf_counter() - pt0

        pt0 = time.perf_counter()
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            if self.save_full_frames:
                self.store.save_frame(frame, ev)
        self.store.flush()
        persist_s += time.perf_counter() - pt0

        if monitor is not None:
            monitor.record_stage("detection", t1 - t0)
            monitor.record_stage("tracking", t2 - t1)
            monitor.record_stage("recognition", rec_s)
            monitor.record_stage("persistence", persist_s)

    def _recognise(self, tr, frame, t):
        return self.identity.recognise_or_register(tr, frame, t, crop_face)

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 8  # bounded prefetch buffer to keep decoder ahead without inflating frame latency or RAM
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=None):
        if depth is None:
            depth = 1 if isinstance(source, LiveSource) else PREFETCH_FRAMES
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    monitor = PerformanceMonitor()
    frames = Prefetcher(source)
    ended = False
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t, monitor=monitor)
            monitor.record_frame(read_t)
    finally:
        frames.close()
    if ended:
        pipeline.finish()

    return monitor.summary(source.frames_read)
