"""
Reference-free caption ensemble (design by the supervising author):

    Medical image -> {LLaVA-1.5, Llama-3.2-V, Qwen2-VL, LLaVA-NeXT} -> captions 1..4
      -> Semantic & candidate analysis
           - Medical entities     : does the caption contain what the prompt asked for
                                    (imaging modality, anatomical region, finding)?
           - Semantic similarity  : mean embedding cosine to the other candidates
           - Clinical consistency : agreement with the other candidates on modality,
                                    anatomy and laterality
      -> Fusion / reranking (weighted sum of per-image min-max normalised signals)
      -> final caption

No reference caption is used for selection. The similarity encoder is deliberately NOT one of
the evaluation encoders (RoBERTa / PubMedBERT BERTScore, BioLORD), so the ensemble does not
select on the metric it is scored with.

Because the ensemble only ever returns one of the candidate captions, its per-image quality
scores are exactly the chosen model's cached per-image scores (`selection_per_sample`); no
metric has to be recomputed for the per-sample measures.
"""
from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

SIM_ENCODER = "sentence-transformers/all-mpnet-base-v2"
SIGNALS = ("entities", "similarity", "consistency")
EQUAL = (1 / 3, 1 / 3, 1 / 3)

# ── controlled vocabularies (case-insensitive regex fragments, word-boundary matched) ──
MODALITY = {
    "ct": r"ct|cect|hrct|computed tomograph\w*",
    "mri": r"mri|mr|magnetic resonance|t1|t2|t1-weighted|t2-weighted|flair|dwi",
    "xray": r"x-?rays?|radiograph\w*|plain film",
    "ultrasound": r"ultrasound|ultrasonograph\w*|sonograph\w*|us|doppler|eus",
    "echo": r"echocardiogra\w*|tee|tte|transesophageal|transthoracic",
    "angiography": r"angiogra\w*|dsa|cta|mra",
    "mammography": r"mammogra\w*",
    "pet": r"pet|pet-ct|positron",
    "nuclear": r"scintigra\w*|spect|bone scan",
    "fluoroscopy": r"fluoroscop\w*|barium|urogra\w*|cholangiogra\w*|ercp",
    "endoscopy": r"endoscop\w*|colonoscop\w*",
    "ophthalmic": r"fundus|oct|fluorescein",
    "panoramic": r"panoramic|orthopantomogra\w*|opg",
}
ANATOMY = {
    "chest": r"chest|thora\w*|lungs?|pulmonar\w*|pleura\w*|mediastin\w*|bronch\w*",
    "heart": r"heart|cardiac|atri\w*|ventric\w*|aort\w*|coronar\w*|pericardi\w*|valv\w*",
    "abdomen": r"abdom\w*|peritone\w*|retroperitone\w*",
    "liver": r"liver|hepat\w*|biliar\w*|gallbladder",
    "pancreas": r"pancrea\w*",
    "kidney": r"kidneys?|renal|ureter\w*|bladder",
    "bowel": r"bowel|colon\w*|intestin\w*|stomach|gastr\w*|duoden\w*|esophag\w*|oesophag\w*",
    "pelvis": r"pelvi\w*|uter\w*|ovar\w*|adnex\w*|prostat\w*",
    "brain": r"brain|cerebr\w*|intracranial|cranial|skull|head",
    "spine": r"spine|spinal|vertebra\w*|cervical|lumbar|sacr\w*|disc",
    "neck": r"neck|thyroid|laryn\w*|pharyn\w*|parotid",
    "breast": r"breasts?",
    "face": r"sinus\w*|nasal|orbit\w*|maxill\w*|mandib\w*|jaw|dental|teeth|tooth",
    "eye": r"eyes?|retina\w*|ocular|macula\w*|optic",
    "upper_limb": r"shoulder|humer\w*|elbow|wrist|hand|fingers?|clavic\w*",
    "lower_limb": r"hip|femur|femoral|knee|patella\w*|tibia\w*|fibula\w*|ankle|foot|feet",
}
LATERALITY = {"left": r"left", "right": r"right", "bilateral": r"bilateral"}
FINDING = (r"mass\w*|lesions?|nodul\w*|effusions?|fractur\w*|cyst\w*|tumou?r\w*|stenos\w*|"
           r"aneurysm\w*|thromb\w*|infiltrat\w*|opacit\w*|ha?emorrhag\w*|o?edema|calcif\w*|"
           r"dilat\w*|enlarg\w*|abscess\w*|obstruct\w*|dissection|herni\w*|pneumo\w*|"
           r"collection|consolidation|atelecta\w*|metasta\w*|carcinom\w*|occlu\w*|"
           r"thicken\w*|destruct\w*|displac\w*|infarct\w*|normal|no (?:significant|abnormal)\w*")


def _compile(d: dict) -> dict:
    return {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in d.items()}


_MOD, _ANA, _LAT = _compile(MODALITY), _compile(ANATOMY), _compile(LATERALITY)
_FIND = re.compile(r"\b(?:" + FINDING + r")\b", re.I)


def extract_entities(caption: str) -> dict:
    c = str(caption)
    return {"modality": {k for k, r in _MOD.items() if r.search(c)},
            "anatomy": {k for k, r in _ANA.items() if r.search(c)},
            "laterality": {k for k, r in _LAT.items() if r.search(c)},
            "finding": bool(_FIND.search(c))}


def entity_coverage(ent: dict) -> float:
    """Share of the three elements the prompt asks for (modality, region, finding) present."""
    return (bool(ent["modality"]) + bool(ent["anatomy"]) + bool(ent["finding"])) / 3


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def consistency(ents: Sequence[dict], i: int) -> float:
    """Mean agreement of candidate i with every other candidate on modality, anatomy and
    laterality. A field is compared only when the other candidate states it; a candidate that
    omits a field the other states scores 0 on that field (specificity is rewarded)."""
    scores = []
    for j, other in enumerate(ents):
        if j == i:
            continue
        per_field = [_jaccard(ents[i][f], other[f]) for f in ("modality", "anatomy", "laterality")
                     if other[f]]
        if per_field:
            scores.append(float(np.mean(per_field)))
    return float(np.mean(scores)) if scores else 0.0


def mean_similarity(emb: np.ndarray, i: int) -> float:
    """Mean cosine of candidate i to the other candidates (rows of `emb` L2-normalised)."""
    sims = emb @ emb[i]
    return float((sims.sum() - sims[i]) / (len(emb) - 1))


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.full(len(x), 0.5) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def score_candidates(captions: Sequence[str], emb: np.ndarray) -> dict:
    """Raw and per-image normalised signals for the candidates of ONE image."""
    ents = [extract_entities(c) for c in captions]
    raw = {"entities": np.array([entity_coverage(e) for e in ents]),
           "similarity": np.array([mean_similarity(emb, i) for i in range(len(captions))]),
           "consistency": np.array([consistency(ents, i) for i in range(len(captions))])}
    return {"raw": raw, "norm": {k: _minmax(v) for k, v in raw.items()}}


def fuse(norm: dict, weights: Sequence[float] = EQUAL) -> np.ndarray:
    return sum(w * norm[s] for w, s in zip(weights, SIGNALS))


def select(fused: np.ndarray, similarity: np.ndarray) -> int:
    """Argmax of the fused score; ties broken by raw similarity, then by candidate order."""
    return int(np.lexsort((np.arange(len(fused)), -similarity, -fused))[0])


def analyse(cands: dict[str, list[str]], embed_fn: Callable[[list[str]], np.ndarray]) -> dict:
    """Compute all signals once. cands: {model_key: [caption for image 0..n-1]}."""
    models = list(cands)
    n = len(next(iter(cands.values())))
    assert all(len(v) == n for v in cands.values()), "all models must caption the same images"
    flat = [cands[m][i] for i in range(n) for m in models]
    E = np.asarray(embed_fn(flat)).reshape(n, len(models), -1)
    per_image = [score_candidates([cands[m][i] for m in models], E[i]) for i in range(n)]
    return {"models": models, "cands": cands, "per_image": per_image, "n": n}


def choose(analysis: dict, weights: Sequence[float] = EQUAL) -> list[int]:
    """Index (into analysis['models']) of the selected candidate for every image."""
    return [select(fuse(p["norm"], weights), p["raw"]["similarity"]) for p in analysis["per_image"]]


def selection_captions(analysis: dict, picks: Sequence[int]) -> list[str]:
    m = analysis["models"]
    return [analysis["cands"][m[k]][i] for i, k in enumerate(picks)]


def selection_per_sample(per_sample_by_model: dict[str, dict[str, list[float]]],
                         models: Sequence[str], picks: Sequence[int]) -> dict[str, list[float]]:
    """Per-image quality of the ensemble = the chosen model's per-image score for that image."""
    metrics = per_sample_by_model[models[0]].keys()
    return {k: [float(per_sample_by_model[models[p]][k][i]) for i, p in enumerate(picks)] for k in metrics}


def selection_counts(models: Sequence[str], picks: Sequence[int]) -> dict[str, int]:
    return {m: int(sum(1 for p in picks if p == j)) for j, m in enumerate(models)}


def oracle_picks(per_sample_by_model: dict, models: Sequence[str], metric: str) -> list[int]:
    """Reference-based UPPER BOUND (uses the reference; reported only as a ceiling)."""
    S = np.array([per_sample_by_model[m][metric] for m in models])
    return [int(k) for k in S.argmax(0)]


def signal_table(analysis: dict) -> dict[str, dict[str, float]]:
    """Mean raw value of each signal per model, across images (to explain selections)."""
    out = {}
    for j, m in enumerate(analysis["models"]):
        out[m] = {s: float(np.mean([p["raw"][s][j] for p in analysis["per_image"]])) for s in SIGNALS}
    return out


ABLATIONS = {
    "fusion (equal weights)": EQUAL,
    "entities only": (1, 0, 0),
    "similarity only": (0, 1, 0),
    "consistency only": (0, 0, 1),
    "entities + similarity": (0.5, 0.5, 0),
    "entities + consistency": (0.5, 0, 0.5),
    "similarity + consistency": (0, 0.5, 0.5),
}


def sentence_embedder(name: str = SIM_ENCODER, device: str | None = None):
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(name, device=device)
    return lambda texts: st.encode(list(texts), normalize_embeddings=True, batch_size=64)
