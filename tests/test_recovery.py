"""Crash recovery tests (torn JSONL line repair and DB-to-JSONL backfill)."""
import json
from pathlib import Path

import numpy as np

from vcount.store import Store
from vcount.visits import Event


def test_recovery_repairs_torn_jsonl_and_missing_rows(tmp_path: Path):
    out = tmp_path / "out"
    store = Store(out)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    fid = store.add_face(emb, 1.0)
    crop = np.full((32, 32, 3), 100, dtype=np.uint8)
    store.add_event(Event(fid, "entry", 1.0, np.array([0, 0, 32, 32]), crop))
    store.add_event(Event(fid, "exit", 3.0, np.array([0, 0, 32, 32]), crop))
    store.close()

    # Corrupt events.jsonl: keep only first line + a torn second line
    p = out / "events.jsonl"
    first_line = p.read_text(encoding="utf-8").splitlines(keepends=True)[0]
    p.write_text(first_line + '{"face_id": 1, "event": "ex', encoding="utf-8")

    # Reopening Store invokes RecoveryManager.reconcile()
    store2 = Store(out)
    store2.close()

    repaired = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    assert len(repaired) == 2
    assert repaired[0]["event"] == "entry"
    assert repaired[1]["event"] == "exit"
