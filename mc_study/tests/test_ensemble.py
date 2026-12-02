import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import ensemble as EN


def test_entity_extraction_on_real_caption_styles():
    e = EN.extract_entities("Axial CT scan of the chest showing a large mass in the right upper lobe.")
    assert e["modality"] == {"ct"} and "chest" in e["anatomy"] and e["laterality"] == {"right"} and e["finding"]
    e = EN.extract_entities("Transesophageal echocardiography showing a large pericardial effusion.")
    assert "echo" in e["modality"] and "heart" in e["anatomy"] and e["finding"]
    e = EN.extract_entities("Panoramic radiograph of the mandible.")
    assert {"panoramic", "xray"} <= e["modality"] and "face" in e["anatomy"] and not e["finding"]
    assert EN.entity_coverage(EN.extract_entities("image")) == 0.0
    assert EN.entity_coverage(EN.extract_entities("CT of the liver showing a cyst")) == 1.0


def test_no_false_hits_inside_words():
    e = EN.extract_entities("The patient was discharged; muscular structure")   # 'us', 'ct' inside words
    assert e["modality"] == set()


def test_consistency_rewards_agreement_and_specificity():
    caps = ["CT of the chest, right lung mass", "CT chest showing a right pleural effusion",
            "MRI of the knee", "Chest image"]
    ents = [EN.extract_entities(c) for c in caps]
    c = [EN.consistency(ents, i) for i in range(4)]
    assert c[0] > c[2] and c[1] > c[2]          # the two agreeing CT-chest captions beat the knee MRI
    assert c[0] > c[3]                          # omitting modality/laterality is penalised


def test_similarity_and_selection():
    emb = np.eye(4)[[0, 0, 0, 1]].astype(float)          # three identical, one orthogonal
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    assert EN.mean_similarity(emb, 0) == pytest.approx(2 / 3)
    assert EN.mean_similarity(emb, 3) == pytest.approx(0.0)
    assert EN.select(np.array([0.2, 0.9, 0.9, 0.1]), np.array([0, 0.3, 0.5, 0])) == 2   # tie → similarity


def test_end_to_end_and_per_sample_bookkeeping():
    cands = {"a": ["CT of the chest showing a right lung mass", "MRI brain"],
             "b": ["CT chest, mass in the right lung", "MRI of the brain showing an infarct"],
             "c": ["Knee radiograph", "brain"]}
    vocab = sorted({w for v in cands.values() for c in v for w in c.lower().split()})
    def embed(texts):
        M = np.array([[t.lower().split().count(w) for w in vocab] for t in texts], float)
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    an = EN.analyse(cands, embed)
    picks = EN.choose(an)
    assert an["models"][picks[0]] in ("a", "b")          # outlier knee caption never chosen
    assert an["models"][picks[1]] != "c"                  # least complete caption never chosen
    per = {m: {"bs": [float(k), float(k) + 0.5]} for k, m in enumerate(an["models"])}
    ps = EN.selection_per_sample(per, an["models"], picks)
    assert ps["bs"] == [float(picks[0]), float(picks[1]) + 0.5]
    assert sum(EN.selection_counts(an["models"], picks).values()) == 2
    assert EN.oracle_picks(per, an["models"], "bs") == [2, 2]
    for w in EN.ABLATIONS.values():
        assert len(EN.choose(an, w)) == 2
    assert set(EN.signal_table(an)["a"]) == set(EN.SIGNALS)
