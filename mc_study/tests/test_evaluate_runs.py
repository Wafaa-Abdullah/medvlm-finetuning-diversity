import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest


def fake_quality(preds, refs, device=None):
    s = [float(len(p) % 7) / 7 for p in preds]
    per = {k: s for k in ["rougeL", "bertscore_general", "bertscore_biomed", "biolord_cosine"]}
    return {"bleu": 0.1, "meteor": 0.2, **{k: float(np.mean(v)) for k, v in per.items()}}, per


def _write(path, caps, refs):
    with open(path, "w") as f:
        for i, (c, r) in enumerate(zip(caps, refs)):
            f.write(json.dumps({"sample_id": i, "generated": c, "reference": r, "error": None}) + "\n")


def test_names_and_legacy_stage():
    import evaluate_runs as E
    assert E.parse_name("/x/paligemma3b__sft__s3407__roco.jsonl") == \
        {"model": "paligemma3b", "stage": "sft", "seed": "s3407", "testset": "roco"}
    assert E.real_stage("paligemma3b", "sft") == "sftresp"
    assert E.real_stage("qwen2vl_7b", "sft") == "sftfull"
    assert E.real_stage("qwen2vl_7b", "sftresp") == "sftresp"
    assert E.real_stage("llava15_7b", "sft") == "sftfull_noeos"        # legacy LLaVA-1.5: no EOS
    assert E.real_stage("llava15_7b", "sftfull") == "sftfull"          # new run: EOS appended
    assert E.real_stage("llama32v_11b", "sft") == "sftfull"
    assert E.real_stage("llavanext_7b", "sft") == "sftfull_noeos"     # template writes literal "<\\s>"


def test_check_rows_rejects_bad_files():
    import evaluate_runs as E
    refs = ["a", "b"]
    E.check_rows([{"sample_id": 0, "reference": "a", "generated": "x"}, {"sample_id": 1, "reference": "b", "generated": "y"}], refs)
    with pytest.raises(AssertionError, match="references differ"):
        E.check_rows([{"sample_id": 0, "reference": "a", "generated": "x"}, {"sample_id": 1, "reference": "Z", "generated": "y"}], refs)
    with pytest.raises(AssertionError, match="expected ids"):
        E.check_rows([{"sample_id": 0, "reference": "a", "generated": "x"}], refs)
    with pytest.raises(AssertionError, match="generation errors"):
        E.check_rows([{"sample_id": 0, "reference": "a", "generated": "", "error": "OOM"},
                      {"sample_id": 1, "reference": "b", "generated": "y"}], refs)


def test_run_end_to_end_with_cache_and_paired(tmp_path, monkeypatch):
    import evaluate_runs as E, metrics as M
    monkeypatch.setattr(M, "quality_report", fake_quality)
    refs = [f"ref caption number {i}" for i in range(40)]
    zs = [f"zero shot caption {i}" for i in range(40)]
    ft = [f"fine tuned caption about region {i % 10}" for i in range(40)]
    pz, pf = tmp_path / "m__zs__sNA__roco.jsonl", tmp_path / "m__sftresp__s3407__roco.jsonl"
    _write(pz, zs, refs); _write(pf, ft, refs)
    rows = E.run([str(pz), str(pf)], refs, str(tmp_path / "cache"), B=50, B_selfbleu=5)
    ft_row = [r for r in rows if r["stage"] == "sftresp"][0]
    assert ft_row["exact_collapse_rate"] == pytest.approx(1 - 10 / 40)
    assert "d_bertscore_biomed" in ft_row and "p_bertscore_biomed" in ft_row
    assert ft_row["pd_exact_collapse_rate_vs_zs"] == pytest.approx(0.75)
    assert ft_row["pp_exact_collapse_rate_vs_zs"] < 0.05
    monkeypatch.setattr(M, "quality_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("should be cached")))
    rows2 = E.run([str(pz), str(pf)], refs, str(tmp_path / "cache"), B=50, B_selfbleu=5)   # quality from cache
    assert rows2[1]["exact_collapse_rate"] == ft_row["exact_collapse_rate"]


def test_permutation_has_no_set_size_bias():
    import metrics as M
    a = [f"unique caption {i} about organ {i}" for i in range(60)]
    b = [f"another unique text {i} on site {i}" for i in range(60)]
    r = M.paired_permutation(a, b, M.exact_collapse_rate, B=200)
    assert r["diff"] == 0.0 and r["p_two_sided"] > 0.5            # identical diversity -> no effect
    c = ["ct abdomen mass"] * 60
    r2 = M.paired_permutation(c, a, M.exact_collapse_rate, B=200)
    assert r2["diff"] > 0.9 and r2["p_two_sided"] < 0.01          # real difference -> detected
    d2 = M.paired_permutation(a, a, lambda x: M.distinct_n(x, 2), B=100)
    assert d2["diff"] == 0.0


def test_mdnorm_variant_uses_separate_cache(tmp_path, monkeypatch):
    import evaluate_runs as E, metrics as M
    monkeypatch.setattr(M, "quality_report", fake_quality)
    refs = [f"ref {i}" for i in range(20)]
    zs = [f"**Imaging Modality:** CT {i}" for i in range(20)]
    pz = tmp_path / "m__zs__sNA__roco.jsonl"; _write(pz, zs, refs)
    assert E.markdown_changes([str(pz)]) == {"m__zs__sNA__roco.jsonl": 20}
    raw = E.run([str(pz)], refs, str(tmp_path / "c"), B=20, B_selfbleu=3)
    md = E.run([str(pz)], refs, str(tmp_path / "c"), B=20, B_selfbleu=3, mdnorm=True)
    assert raw[0]["variant"] == "raw" and md[0]["variant"] == "md-normalized"
    assert sorted(os.listdir(tmp_path / "c")) == ["evalq__m__zs__sNA__roco.json", "evalqmd__m__zs__sNA__roco.json"]
