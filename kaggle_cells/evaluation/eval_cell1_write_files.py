# ── خلية 1: كتابة أحدث metrics.py + evaluate_runs.py ──
import os
WD = os.environ.get('MC_WORK_DIR', '/kaggle/working/mc_study')
open(os.path.join(WD, 'metrics.py'), 'w').write(r'''"""
One evaluation module for every table in the paper.

Diversity metrics are pure-python (no GPU, no downloads) and unit-tested.
Quality metrics lazy-load their backbones.

Statistical note (why the old bootstrap failed):
    Resampling captions WITH replacement manufactures duplicates. Even if all
    300 captions are unique, a bootstrap sample of 300 contains only ~63.2%
    distinct items (1 - 1/e), i.e. ~36.8% "collapse" out of nothing. Every
    model therefore looked similar. Diversity metrics must be resampled
    WITHOUT replacement (subsampling); see `subsample_interval`.
    Per-sample quality scores (BERTScore etc.) are ordinary means, so the
    usual paired bootstrap with replacement is valid for them.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Callable, Sequence

import numpy as np

_WORD = re.compile(r"\w+")


def tokens(t: str) -> list[str]:
    return _WORD.findall(str(t).lower())


def normalize(t: str) -> str:
    return " ".join(str(t).strip().lower().split())


_MD_INLINE = re.compile(r"\*\*|__|`")
_MD_LINE = re.compile(r"^\s*(?:#{1,6}\s+|[-*\u2022]\s+)", re.MULTILINE)


def strip_markdown(t: str) -> str:
    """Remove markdown SYNTAX only (bold/italic markers, headers, bullet marks) and collapse
    whitespace. Field labels such as 'Imaging Modality:' are model content and are kept."""
    t = _MD_LINE.sub("", str(t))
    t = _MD_INLINE.sub("", t)
    return " ".join(t.split())


def _non_empty(caps: Sequence[str]) -> list[str]:
    return [c for c in caps if str(c).strip()]


# ═════════════════════ Diversity ═════════════════════
def exact_collapse_rate(caps: Sequence[str]) -> float:
    """1 - u/n over non-empty captions. Max is 1 - 1/n (all identical), not 1."""
    ne = _non_empty(caps)
    if not ne:
        return float("nan")
    return 1.0 - len({normalize(c) for c in ne}) / len(ne)


def exact_duplicate_share(caps: Sequence[str]) -> float:
    """Fraction of captions that have at least one exact twin (more intuitive companion)."""
    ne = [normalize(c) for c in _non_empty(caps)]
    if not ne:
        return float("nan")
    cnt = Counter(ne)
    return sum(cnt[c] > 1 for c in ne) / len(ne)


def near_duplicate_rate(caps: Sequence[str], thr: float = 0.7) -> float:
    """Fraction of captions whose word-set Jaccard with >=1 other caption is >= thr."""
    sets = [frozenset(tokens(c)) for c in _non_empty(caps)]
    n = len(sets)
    if n < 2:
        return float("nan")
    flag = np.zeros(n, dtype=bool)
    for i, j in itertools.combinations(range(n), 2):
        a, b = sets[i], sets[j]
        u = len(a | b)
        if u and len(a & b) / u >= thr:
            flag[i] = flag[j] = True
    return float(flag.mean())


def distinct_n(caps: Sequence[str], n: int) -> float:
    grams = [tuple(t[i:i + n]) for c in _non_empty(caps) for t in [tokens(c)]
             for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def self_bleu(caps: Sequence[str], max_n: int | None = None) -> float:
    """Mean sentence-BLEU of each caption against all others (0-100, higher = less diverse)."""
    from sacrebleu.metrics import BLEU
    bleu = BLEU(effective_order=True)
    ne = _non_empty(caps)
    if max_n and len(ne) > max_n:
        ne = list(np.random.default_rng(0).choice(ne, max_n, replace=False))
    if len(ne) < 2:
        return float("nan")
    scores = [bleu.sentence_score(h, ne[:i] + ne[i + 1:]).score for i, h in enumerate(ne)]
    return float(np.mean(scores))


def has_repetition_loop(caption: str, n: int = 4, min_count: int = 3) -> bool:
    """True if some word n-gram occurs >= min_count times inside ONE caption
    (degenerate looping, e.g. 'a 1-year history of a 1-year history of ...')."""
    t = tokens(caption)
    grams = Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    return any(c >= min_count for c in grams.values())


def intra_repetition_rate(caps: Sequence[str], n: int = 4, min_count: int = 3) -> float:
    ne = _non_empty(caps)
    return sum(has_repetition_loop(c, n, min_count) for c in ne) / len(ne) if ne else float("nan")


def top_prefix_share(caps: Sequence[str], k: int = 3) -> float:
    """Share of captions that start with the single most common k-word opening
    (templated openings such as 'This is a ...' that whole-caption metrics miss)."""
    heads = [tuple(tokens(c)[:k]) for c in _non_empty(caps)]
    heads = [h for h in heads if len(h) == k]
    return Counter(heads).most_common(1)[0][1] / len(heads) if heads else float("nan")


def diversity_report(caps: Sequence[str], near_thr: float = 0.7) -> dict:
    ne = _non_empty(caps)
    lens = [len(tokens(c)) for c in ne]
    vocab = {w for c in ne for w in tokens(c)}
    top = Counter(normalize(c) for c in ne).most_common(1)
    return {
        "n": len(caps),
        "n_empty": len(caps) - len(ne),
        "exact_collapse_rate": exact_collapse_rate(caps),
        "exact_duplicate_share": exact_duplicate_share(caps),
        "near_duplicate_rate": near_duplicate_rate(caps, near_thr),
        "distinct_1": distinct_n(caps, 1),
        "distinct_2": distinct_n(caps, 2),
        "self_bleu": self_bleu(caps),
        "vocab_size": len(vocab),
        "mean_len_words": float(np.mean(lens)) if lens else float("nan"),
        "intra_repetition_rate": intra_repetition_rate(caps),
        "top_prefix3_share": top_prefix_share(caps, 3),
        "top_caption_share": top[0][1] / len(ne) if top else float("nan"),
        "top_caption": (top[0][0] if top[0][1] > 1 else "(no repeats)") if top else "",
    }


# ═════════════════════ Resampling ═════════════════════
def subsample_interval(  # NOTE: not used for reported numbers (n-dependence); see paired_permutation
caps: Sequence[str], fn: Callable[[Sequence[str]], float],
                       frac: float = 0.8, B: int = 1000, seed: int = 0,
                       alpha: float = 0.05) -> dict:
    """Stability interval for a set-level diversity metric via subsampling WITHOUT replacement.

    Interpreted as: variability of the metric across random subsets of size m=frac*n.
    (Set-level metrics depend on n, so report m alongside the interval.)
    """
    caps = list(caps)
    rng = np.random.default_rng(seed)
    m = int(round(frac * len(caps)))
    vals = np.array([fn([caps[i] for i in rng.choice(len(caps), m, replace=False)])
                     for _ in range(B)])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": fn(caps), "lo": float(lo), "hi": float(hi), "m": m, "B": B}


def paired_permutation(caps_a: Sequence[str], caps_b: Sequence[str],
                       fn: Callable[[Sequence[str]], float], B: int = 1000, seed: int = 0) -> dict:
    """Test fn(A) - fn(B) for two systems captioning the SAME images, at the full set size.

    Under H0 (systems exchangeable), each image's pair of captions can be swapped.
    Set-level diversity metrics depend on n, so resampling to a smaller n is invalid;
    permutation keeps n fixed. Returns observed diff and two-sided p (with +1 correction).
    """
    a, b = list(caps_a), list(caps_b)
    assert len(a) == len(b)
    obs = fn(a) - fn(b)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(B):
        swap = rng.random(len(a)) < 0.5
        pa = [y if s else x for x, y, s in zip(a, b, swap)]
        pb = [x if s else y for x, y, s in zip(a, b, swap)]
        hits += abs(fn(pa) - fn(pb)) >= abs(obs) - 1e-12
    return {"diff": float(obs), "p_two_sided": (hits + 1) / (B + 1), "B": B}


class _PairedPermEngine:
    """EXACT fast replacement for `paired_permutation` with the four set-level diversity metrics.

    The naive loop recomputes every metric from strings for each permutation; for Self-BLEU that is
    300 sentence-BLEU calls against 299 references per set, which takes hours for long (looping)
    captions. Here all statistics are precomputed once on the pooled 2n captions:
      * near-duplicate: the 2n x 2n Jaccard >= thr matrix, indexed per permutation;
      * Self-BLEU: sacrebleu's own n-gram counts / token lengths, with the "max count over the other
        references" obtained from column-wise top-1/top-2 counts, and sacrebleu's own
        `_compute_score_from_stats` for the score (identical closest-ref-length rule).
    The RNG stream (seed, `rng.random(n) < 0.5` per permutation) and the tie tolerance are the same
    as `paired_permutation`, so the returned diffs and p-values are identical (verified in tests)."""

    def __init__(self, caps_a, caps_b, near_thr: float = 0.7):
        a, b = [str(x) for x in caps_a], [str(x) for x in caps_b]
        assert len(a) == len(b)
        self.n, self.pool = len(a), a + b
        if not all(c.strip() for c in self.pool):
            raise ValueError("empty captions present; use paired_permutation")
        self.thr = near_thr
        self._near, self._bleu = None, None

    def idx(self, swap):
        i = np.arange(self.n)
        return np.where(swap, i + self.n, i), np.where(swap, i, i + self.n)

    # ── near-duplicate ──
    def _near_prep(self):
        sets = [frozenset(tokens(c)) for c in self.pool]
        m = len(sets)
        M = np.zeros((m, m), dtype=bool)
        for i in range(m):
            si = sets[i]
            for j in range(i + 1, m):
                u = len(si | sets[j])
                if u and len(si & sets[j]) / u >= self.thr:
                    M[i, j] = M[j, i] = True
        self._near = M

    def near(self, ix):
        if self._near is None:
            self._near_prep()
        return float(self._near[np.ix_(ix, ix)].any(1).mean())

    # ── Self-BLEU ──
    def _bleu_prep(self):
        from sacrebleu.metrics import BLEU
        from sacrebleu.metrics.helpers import extract_all_word_ngrams
        bleu = BLEU(effective_order=True)
        grams, lens = [], []
        for c in self.pool:
            g, L = extract_all_word_ngrams(bleu._preprocess_segment(c), 1, bleu.max_ngram_order)
            grams.append(g); lens.append(L)
        docfreq = Counter(k for g in grams for k in g)
        shared = sorted(k for k, v in docfreq.items() if v >= 2)   # n-grams in 1 caption never match
        col = {k: j for j, k in enumerate(shared)}
        X = np.zeros((len(self.pool), len(shared)), dtype=np.int32)
        total = np.zeros((len(self.pool), bleu.max_ngram_order), dtype=np.int64)
        for r, g in enumerate(grams):
            for k, v in g.items():
                total[r, len(k) - 1] += v
                if k in col:
                    X[r, col[k]] = v
        order = np.zeros((len(shared), bleu.max_ngram_order), dtype=np.int64)
        for j, k in enumerate(shared):
            order[j, len(k) - 1] = 1
        self._bleu = dict(bleu=bleu, X=X, total=total, order=order, lens=np.array(lens))

    def self_bleu(self, ix):
        if self._bleu is None:
            self._bleu_prep()
        d = self._bleu
        X, lens = d["X"][ix], d["lens"][ix]
        top1 = X.max(0)
        at_top = X == top1
        cnt_top = at_top.sum(0)
        second = np.where(at_top, -1, X).max(0)
        top2 = np.where(cnt_top >= 2, top1, np.maximum(second, 0))
        max_other = np.where(at_top, top2, top1)                 # max count over the OTHER captions
        correct = np.minimum(X, max_other) @ d["order"]
        total = d["total"][ix]
        diff = np.abs(lens[:, None] - lens[None, :]).astype(float)
        np.fill_diagonal(diff, np.inf)
        key = diff * 1e6 + lens[None, :]                          # closest length, ties -> shorter
        ref_len = lens[key.argmin(1)]
        bleu = d["bleu"]
        s = [bleu._compute_score_from_stats([int(lens[i]), int(ref_len[i])] + correct[i].tolist()
                                            + total[i].tolist()).score for i in range(len(ix))]
        return float(np.mean(s))

    # ── cheap metrics: reuse the reference implementations ──
    def exact(self, ix):
        return exact_collapse_rate([self.pool[i] for i in ix])

    def distinct2(self, ix):
        return distinct_n([self.pool[i] for i in ix], 2)

    def fn(self, name):
        return {"exact_collapse_rate": self.exact, "near_duplicate_rate": self.near,
                "distinct_2": self.distinct2, "self_bleu": self.self_bleu}[name]

    def test(self, name: str, B: int, seed: int = 0) -> dict:
        f = self.fn(name)
        ia, ib = self.idx(np.zeros(self.n, dtype=bool))
        obs = f(ia) - f(ib)
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(B):
            ia, ib = self.idx(rng.random(self.n) < 0.5)
            hits += abs(f(ia) - f(ib)) >= abs(obs) - 1e-12
        return {"diff": float(obs), "p_two_sided": (hits + 1) / (B + 1), "B": B}


def fast_diversity_permutations(caps_a, caps_b, near_thr: float = 0.7, B: int = 1000,
                                B_selfbleu: int = 200, seed: int = 0) -> dict:
    """{metric: paired_permutation-equivalent result} for the four set-level diversity metrics."""
    eng = _PairedPermEngine(caps_a, caps_b, near_thr)
    return {k: eng.test(k, B_selfbleu if k == "self_bleu" else B, seed)
            for k in ("exact_collapse_rate", "near_duplicate_rate", "distinct_2", "self_bleu")}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], B: int = 10000,
                     seed: int = 0) -> dict:
    """Paired bootstrap for mean(a) - mean(b) over the SAME test items."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "p_two_sided": float(min(p, 1.0))}


# ═════════════════════ Quality (reference-based) ═════════════════════
def quality_report(preds: Sequence[str], refs: Sequence[str], cfg=None,
                   device: str | None = None) -> tuple[dict, dict]:
    """Returns (aggregate, per_sample). Empty predictions are scored, not dropped."""
    import evaluate
    from bert_score import BERTScorer

    if cfg is None:
        from config import EVAL as cfg
    preds = [p if str(p).strip() else "." for p in preds]   # empty -> scored as garbage
    refs = list(refs)

    per = {}
    agg = {
        "bleu": evaluate.load("bleu").compute(predictions=preds, references=[[r] for r in refs])["bleu"],
        "meteor": evaluate.load("meteor").compute(predictions=preds, references=refs)["meteor"],
    }
    rl = evaluate.load("rouge").compute(predictions=preds, references=refs, use_aggregator=False)["rougeL"]
    per["rougeL"] = list(map(float, rl))

    gen = BERTScorer(model_type=cfg.bertscore_general, lang="en", device=device)
    per["bertscore_general"] = gen.score(preds, refs)[2].tolist()
    del gen

    med = BERTScorer(model_type=cfg.bertscore_biomed, num_layers=cfg.bertscore_biomed_layers,
                     lang="en", device=device)
    med._tokenizer.model_max_length = 512
    per["bertscore_biomed"] = med.score(preds, refs)[2].tolist()
    del med

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg.biolord, device=device)
    ep = st.encode(preds, normalize_embeddings=True, batch_size=64)
    er = st.encode(refs, normalize_embeddings=True, batch_size=64)
    per["biolord_cosine"] = (ep * er).sum(1).tolist()

    for k, v in per.items():
        agg[k] = float(np.mean(v))
    return agg, per
''')
open(os.path.join(WD, 'evaluate_runs.py'), 'w').write(r'''"""
Final evaluation of saved generation files. Same function for every model, so
every number in every table is produced identically.

For each file:
  * integrity checks (300 rows, ids 0..299, references match the frozen manifest)
  * quality: BLEU, METEOR, ROUGE-L, BERTScore (roberta-large, PubMedBERT), BioLORD cosine
    — per-sample scores kept for paired tests
  * diversity: exact, near-duplicate, distinct-2, self-BLEU (+ descriptors), at n=300
  * paired bootstrap of every per-sample quality metric vs. the model's zero-shot
  * paired PERMUTATION test of every diversity metric vs. zero-shot and between
    requested stage pairs (set-level metrics depend on n, so no subsampling CIs)
"""
from __future__ import annotations

import json
import os

import config as C
import metrics as M

PER_SAMPLE = ["rougeL", "bertscore_general", "bertscore_biomed", "biolord_cosine"]


def parse_name(path: str) -> dict:
    model, stage, seed, testset = os.path.basename(path)[:-len(".jsonl")].split("__")
    return {"model": model, "stage": stage, "seed": seed, "testset": testset}


def real_stage(model: str, stage: str) -> str:
    """Legacy 'sft' runs: PaliGemma was trained response-only; chat models on the full sequence.
    LLaVA-1.5 and LLaVA-NeXT legacy runs additionally lacked a supervised stop token, so they are
    a distinct condition ('sftfull_noeos') from any later 'sftfull' run, which appends EOS."""
    if stage == "sft":
        if model == "paligemma3b":
            return "sftresp"
        # LLaVA-1.5's template adds no stop token; LLaVA-NeXT's writes a literal "<\\s>" string
        # instead of the </s> token. In both, the legacy run never supervised a real EOS.
        return "sftfull_noeos" if model in ("llava15_7b", "llavanext_7b") else "sftfull"
    return stage


def check_rows(rows: list[dict], refs: list[str]) -> list[str]:
    ids = [r["sample_id"] for r in rows]
    assert ids == list(range(len(refs))), f"expected ids 0..{len(refs)-1}, got {len(ids)} rows"
    bad = [r["sample_id"] for r in rows if r["reference"].strip() != refs[r["sample_id"]].strip()]
    assert not bad, f"references differ from manifest at {bad[:5]}"
    errs = [r["sample_id"] for r in rows if r.get("error")]
    assert not errs, f"{len(errs)} rows have generation errors, e.g. {errs[:5]}"
    return [r["generated"] for r in rows]


def div_fns():
    thr = C.EVAL.near_dup_jaccard
    return {"exact_collapse_rate": M.exact_collapse_rate,
            "near_duplicate_rate": lambda c: M.near_duplicate_rate(c, thr),
            "distinct_2": lambda c: M.distinct_n(c, 2),
            "self_bleu": M.self_bleu}


def diversity_point(caps: list[str]) -> dict:
    rep = M.diversity_report(caps, C.EVAL.near_dup_jaccard)
    rep.pop("n", None)
    return rep


def perm_tests(caps_a, caps_b, tag: str, B: int = 1000, B_selfbleu: int = 200) -> dict:
    """Paired permutation tests (full n) for the set-level diversity metrics. Uses the exact
    vectorised engine; falls back to the reference loop if a set contains empty captions."""
    import time
    t0, out = time.time(), {}
    try:
        res = M.fast_diversity_permutations(caps_a, caps_b, C.EVAL.near_dup_jaccard, B, B_selfbleu)
    except ValueError:
        res = {name: M.paired_permutation(caps_a, caps_b, fn, B=B_selfbleu if name == "self_bleu" else B)
               for name, fn in div_fns().items()}
    for name, r in res.items():
        out[f"pd_{name}_{tag}"], out[f"pp_{name}_{tag}"] = r["diff"], r["p_two_sided"]
    print(f"   permutation tests {tag}: {time.time() - t0:.0f}s")
    return out


def evaluate_file(path: str, refs: list[str], quality_fn=None, device=None, cached_quality=None,
                  mdnorm: bool = False):
    import generate as G
    quality_fn = quality_fn or M.quality_report
    meta = parse_name(path)
    meta["stage_real"] = real_stage(meta["model"], meta["stage"])
    meta["variant"] = "md-normalized" if mdnorm else "raw"
    caps = check_rows(G.read_jsonl(path), refs)
    if mdnorm:
        caps = [M.strip_markdown(c) for c in caps]
    agg, per = cached_quality if cached_quality else quality_fn(caps, refs, device=device)
    row = {**meta, **{f"q_{k}": v for k, v in agg.items()}, **diversity_point(caps)}
    return row, per, caps


def paired_vs(per_a: dict, per_b: dict, B: int = 10000) -> dict:
    """mean(a) - mean(b) with 95% CI and p, for each per-sample metric."""
    out = {}
    for k in PER_SAMPLE:
        r = M.paired_bootstrap(per_a[k], per_b[k], B=B)
        out.update({f"d_{k}": r["diff"], f"d_{k}_lo": r["lo"], f"d_{k}_hi": r["hi"], f"p_{k}": r["p_two_sided"]})
    return out


def markdown_changes(paths: list[str]) -> dict:
    """How many captions per file the markdown normalisation would change (0 = skip it)."""
    import generate as G
    return {os.path.basename(p): sum(M.strip_markdown(r["generated"]) != " ".join(r["generated"].split())
                                     for r in G.read_jsonl(p)) for p in paths}


def run(paths: list[str], refs: list[str], cache_dir: str, api=None, device=None,
        pairs: list[tuple[str, str]] = (("sftresp", "sftfull"), ("sftfull", "sftfull_noeos"),
                                        ("sftresp", "sftfull_noeos")),
        B: int = 1000, B_selfbleu: int = 200, mdnorm: bool = False) -> list[dict]:
    """Evaluate files. Per-sample QUALITY scores are cached (the expensive part, reused from the
    v1 cache if present); diversity and permutation tests are always recomputed from the captions."""
    os.makedirs(cache_dir, exist_ok=True)
    results, per_by, caps_by = [], {}, {}
    for p in paths:
        base = os.path.basename(p).replace(".jsonl", ".json")
        cache = os.path.join(cache_dir, ("evalqmd__" if mdnorm else "evalq__") + base)
        old = os.path.join(cache_dir, "eval__" + base)
        cq = None
        for c in ((cache,) if mdnorm else (cache, old)):
            if os.path.exists(c):
                blob = json.load(open(c))
                cq = ({k[2:]: v for k, v in blob["row"].items() if k.startswith("q_")}, blob["per_sample"])
                print("quality cached ", os.path.basename(p)); break
        if cq is None:
            print("scoring quality", os.path.basename(p))
        row, per, caps = evaluate_file(p, refs, device=device, cached_quality=cq, mdnorm=mdnorm)
        if cq is None or not os.path.exists(cache):
            json.dump({"row": {k: v for k, v in row.items() if k.startswith("q_")}, "per_sample": per,
                       "fingerprint": C.config_fingerprint()}, open(cache, "w"))
            if api is not None:
                api.upload_file(path_or_fileobj=cache, path_in_repo="metrics/" + os.path.basename(cache),
                                repo_id=C.HF_RESULTS_REPO, repo_type="dataset")
        key = (row["model"], row["stage_real"], row["seed"], row["testset"])
        results.append(row); per_by[key] = per; caps_by[key] = caps
    for row in results:
        k = (row["model"], row["stage_real"], row["seed"], row["testset"])
        zk = (row["model"], "zs", "sNA", row["testset"])
        if row["stage_real"] != "zs" and zk in per_by:
            print("tests vs zs    ", row["stage_real"], row["seed"])
            row.update(paired_vs(per_by[k], per_by[zk]))
            row.update(perm_tests(caps_by[k], caps_by[zk], "vs_zs", B, B_selfbleu))
        for a, b in pairs:
            kb = (row["model"], b, row["seed"], row["testset"])
            if row["stage_real"] == a and kb in caps_by:
                print(f"tests {a} vs {b}", row["seed"])
                row.update(perm_tests(caps_by[k], caps_by[kb], f"vs_{b}", B, B_selfbleu))
                for m in PER_SAMPLE:
                    r = M.paired_bootstrap(per_by[k][m], per_by[kb][m])
                    row[f"d_{m}_vs_{b}"], row[f"p_{m}_vs_{b}"] = r["diff"], r["p_two_sided"]
    return results
''')
print('✅ metrics.py + evaluate_runs.py written to', WD)
