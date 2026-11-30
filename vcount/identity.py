"""Visitor identity manager: coordinates face alignment, quality gating, ArcFace embedding, and gallery matching."""
from .align import GOOD_FACE_PX, align_face, face_quality, frontalness


class VisitorIdentityManager:
    """Resolves track identities with track-level embedding caching and periodic re-verification."""

    def __init__(self, embedder, gallery, store, registration_min_quality: float, reid_interval_s: float = 0.5):
        self.embedder = embedder
        self.gallery = gallery
        self.store = store
        self.log = store.log
        self.registration_min_quality = registration_min_quality
        self.reid_interval_s = reid_interval_s

    def should_recognise(self, tr, t: float) -> bool:
        """Always recognise unidentified tracks; re-verify identified tracks periodically."""
        if tr.face_id is None:
            return True
        if tr.last_rec_t < 0:
            return True
        return (t - tr.last_rec_t) >= self.reid_interval_s

    def recognise_or_register(self, tr, frame, t: float, crop_fn, active_face_ids: set[int] | None = None) -> bool:
        """Run alignment, quality gate, embedding, and gallery match/registration. Returns True if embedded."""
        # Fast geometric pre-check avoids warpAffine + Laplacian on small or side-on faces.
        pre_q = min(tr.det.score, min(1.0, tr.det.size / GOOD_FACE_PX), frontalness(tr.det.kps))
        if pre_q < self.registration_min_quality:
            return False

        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return False

        emb = self.embedder.embed(aligned)
        tr.last_rec_t = t
        if quality > tr.best_quality:
            tr.best_quality = quality

        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                if active_face_ids and best_id in active_face_ids:
                    # Another active track already holds this visitor ID in the current frame.
                    return True
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return True

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_fn(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)
        return True
