"""Evaluation contract tests (eval.py check_output compatibility)."""
from pathlib import Path

import numpy as np

import eval as eval_mod
from vcount.store import Store
from vcount.visits import Event


def test_eval_check_output_passes_on_store_output(tmp_path: Path):
    out = tmp_path / "out"
    store = Store(out)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    fid = store.add_face(emb, 1.0)
    crop = np.full((32, 32, 3), 200, dtype=np.uint8)
    store.add_event(Event(fid, "entry", 1.0, np.array([10, 10, 42, 42]), crop))
    store.add_event(Event(fid, "exit", 4.0, np.array([10, 10, 42, 42]), crop))
    store.close()

    problems, summary = eval_mod.check_output(out)
    assert problems == []
    assert summary["events"] == 2
    assert summary["visitors"] == 1
    assert summary["faces_table"] == 1
