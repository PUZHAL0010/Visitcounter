"""Entry/exit event engine tests (single entry/exit per visit, re-entry)."""
import numpy as np

from vcount.visits import Visits


def test_visits_reentry_generates_two_distinct_visits():
    v = Visits(exit_grace_s=1.0)
    bbox = np.array([0, 0, 20, 20], dtype=np.float32)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)

    e1 = v.seen(5, 1.0, bbox, crop, 1.0, bbox, crop)
    assert e1 is not None and e1.event == "entry"
    assert v.seen(5, 1.5, bbox, crop, 1.0, bbox, crop) is None

    exits = v.expire(3.0)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 1.5

    # Re-entry after exit opens a new visit
    e2 = v.seen(5, 4.0, bbox, crop, 4.0, bbox, crop)
    assert e2 is not None and e2.event == "entry"
    exits2 = v.close_all()
    assert len(exits2) == 1 and exits2[0].event == "exit"
