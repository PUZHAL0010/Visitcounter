"""Recognition & Gallery tests (bounded memory, incremental matrix, similarity)."""
import numpy as np

from vcount.recognition import Gallery


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_gallery_respects_max_per_id_and_preserves_anchor():
    gal = Gallery(threshold=0.4, max_per_id=5)
    anchor = _unit_vec(100)
    gal.add(1, anchor)
    for i in range(20):
        gal.add(1, _unit_vec(200 + i))
    assert len(gal.embs[1]) == 5
    assert np.allclose(gal.embs[1][0], anchor)


def test_gallery_incremental_matrix_matches_new_and_existing_ids():
    gal = Gallery(threshold=0.5, max_per_id=8)
    v1 = _unit_vec(1)
    v2 = _unit_vec(2)
    gal.add(10, v1)
    assert gal.match(v1)[0] == 10
    gal.add(20, v2)
    fid, sim = gal.match(v2)
    assert fid == 20 and sim > 0.99
    assert gal.similarity(999, v1) == -1.0
