import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import metrics as M

W = ("ct mri chest lung mass right left axial image showing the of a large small lesion "
     "effusion brain liver cyst contrast enhanced with arrow sagittal coronal view").split()


def _caps(rng, n, loops=False):
    out = []
    for _ in range(n):
        c = " ".join(rng.choice(W, rng.integers(3, 25)))
        if loops and rng.random() < 0.4:
            c = c + " " + " ".join(["the mass in the right lung"] * rng.integers(3, 8))
        if rng.random() < 0.15 and out:
            c = out[rng.integers(len(out))]                 # exact duplicates
        out.append(c.capitalize() + ("." if rng.random() < 0.5 else ""))
    return out


def test_fast_engine_matches_reference_loop_exactly():
    rng = np.random.default_rng(1)
    a, b = _caps(rng, 40), _caps(rng, 40, loops=True)
    fast = M.fast_diversity_permutations(a, b, 0.7, B=30, B_selfbleu=12)
    fns = {"exact_collapse_rate": M.exact_collapse_rate,
           "near_duplicate_rate": lambda c: M.near_duplicate_rate(c, 0.7),
           "distinct_2": lambda c: M.distinct_n(c, 2), "self_bleu": M.self_bleu}
    for k, fn in fns.items():
        ref = M.paired_permutation(a, b, fn, B=12 if k == "self_bleu" else 30)
        assert fast[k]["diff"] == ref["diff"], k
        assert fast[k]["p_two_sided"] == ref["p_two_sided"], k


def test_self_bleu_point_matches_sacrebleu():
    rng = np.random.default_rng(2)
    a, b = _caps(rng, 25, loops=True), _caps(rng, 25)
    eng = M._PairedPermEngine(a, b)
    ia, ib = eng.idx(np.zeros(25, dtype=bool))
    assert eng.self_bleu(ia) == M.self_bleu(a) and eng.self_bleu(ib) == M.self_bleu(b)
    assert eng.near(ia) == M.near_duplicate_rate(a, 0.7)
