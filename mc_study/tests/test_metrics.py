import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import metrics as M

UNIQUE = [f"ct scan of the region {i} showing finding number {i}" for i in range(300)]
COLLAPSED = ["ct scan of the abdomen showing a mass"] * 300


def test_exact_collapse_bounds():
    assert M.exact_collapse_rate(UNIQUE) == 0.0
    assert M.exact_collapse_rate(COLLAPSED) == pytest.approx(1 - 1 / 300)   # max is NOT 1.0


def test_normalization_and_empty():
    caps = ["CT  scan", "ct scan", "", "   ", "MRI brain"]
    assert M.exact_collapse_rate(caps) == pytest.approx(1 - 2 / 3)
    assert M.diversity_report(caps)["n_empty"] == 2


def test_near_duplicate_catches_one_word_changes():
    caps = ["axial ct of the chest showing a nodule",
            "axial ct of the chest showing a mass",       # Jaccard 7/9 = 0.78
            "sagittal mri of the lumbar spine"]
    assert M.exact_collapse_rate(caps) == 0.0
    assert M.near_duplicate_rate(caps, 0.7) == pytest.approx(2 / 3)


def test_distinct_and_self_bleu_direction():
    assert M.distinct_n(COLLAPSED, 2) < M.distinct_n(UNIQUE, 2)
    assert M.self_bleu(COLLAPSED[:50]) == pytest.approx(100.0)
    assert M.self_bleu(UNIQUE[:50]) < 100.0


def test_with_replacement_bootstrap_manufactures_collapse():
    """Documents the bug in the old analysis: all-unique set -> ~36.8% fake collapse."""
    rng = np.random.default_rng(0)
    fake = [M.exact_collapse_rate([UNIQUE[i] for i in rng.integers(0, 300, 300)])
            for _ in range(500)]
    expected = (1 - 1 / 300) ** 300          # ≈ 1/e ≈ 0.366
    assert np.mean(fake) == pytest.approx(expected, abs=0.02)


def test_subsampling_is_unbiased_for_unique_set():
    r = M.subsample_interval(UNIQUE, M.exact_collapse_rate, B=200)
    assert r["point"] == r["lo"] == r["hi"] == 0.0


def test_paired_bootstrap_detects_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0.9, 0.02, 300)
    r = M.paired_bootstrap(a, a - 0.01)
    assert r["lo"] > 0 and r["p_two_sided"] < 0.01
    r0 = M.paired_bootstrap(a, a)
    assert r0["diff"] == 0.0


def test_intra_caption_repetition_loop():
    loop = "A 3-month-old infant with heart disease. " * 4
    assert M.has_repetition_loop(loop)
    assert not M.has_repetition_loop("Lateral radiograph showing a fracture of the humeral head with a fragment of the humeral head.")
    assert M.intra_repetition_rate([loop, "ct of the chest", ""]) == 0.5


def test_top_prefix_share_catches_templated_openings():
    caps = ["This is a CT of the chest", "This is a mammogram", "This is a knee MRI", "Axial CT of the brain"]
    assert M.top_prefix_share(caps, 3) == 0.75
    assert M.top_prefix_share(["a b c", "d e f"], 3) == 0.5


def test_strip_markdown_removes_syntax_only():
    raw = "**Imaging Modality:** MRI\n\n* **Anatomical Region:** Pelvis\n# Finding\n- a __large__ mass"
    assert M.strip_markdown(raw) == "Imaging Modality: MRI Anatomical Region: Pelvis Finding a large mass"
    assert M.strip_markdown("CT of the chest.") == "CT of the chest."
    assert M.strip_markdown("Chest X-ray: 2 * 3 cm nodule") == "Chest X-ray: 2 * 3 cm nodule"   # mid-line * kept
