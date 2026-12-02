# ═══ خلية 1 من 2: التثبيت — بعدها Restart session ═══
!rm -rf /kaggle/working/unsloth_compiled_cache
!pip install -q "unsloth==2026.10.7" "transformers==5.16.1"   # نفس نسخة الـnucleus seed 1 بالظبط (مفيش تدريب هنا)
!pip install -q sacrebleu rouge-score imagehash bert-score sentence-transformers evaluate pyarrow
print('✅ Run → Restart session دلوقتي، وبعدين شغّلي خلية 2')

# ═══ Ensemble v2 — المرحلة A: توليد الـcandidates (GPU T4) — خلية 2 من 2 ═══
# Settings: Accelerator = GPU T4 · Internet On · Secret HF_TOKEN. غيّري PART بس. مفيش تدريب.
# التوليد ده لتصميم ensemble أقوى: كل الاختيارات هتتعمل على الـvalidation بس، والـtest/MultiCaRe هيتقيّموا مرة واحدة بعد ما الخطة تتحفظ.
#   PART 1 PaliGemma · 2 Qwen2-VL · 3 Qwen3-VL · 4 Llama-3.2-Vision:
#       validation (300 صورة: val[30:330]، الـmonitor مستبعد) × {greedy, beam3, nuc1, nuc2, nuc3}
#       MultiCaRe (300 صورة)                               × {beam3, nuc1, nuc2, nuc3}   (الـgreedy موجود)
#   PART 5 LLaVA-1.5 + LLaVA-NeXT: validation × greedy   (الـtest والـMultiCaRe greedy موجودين)
#   PART 6–10 (جديد، بطلب المراجعة): test نضيف جديد (300 صورة ROCO test عمرها ما اتشافت) — ده الـtest الأساسي للـensemble v2:
#       6 PaliGemma · 7 Qwen2-VL · 8 Qwen3-VL · 9 Llama-3.2-Vision → {greedy, beam3, nuc1, nuc2, nuc3} · 10 LLaVA-1.5 + LLaVA-NeXT → greedy
# الـROCO test candidates كلها موجودة خلاص (greedy + beam3 + nuc1–3). لو الـsession وقعت شغّليها تاني بنفس الـPART: بتكمّل.
import subprocess, sys, os, json
WD = '/kaggle/working/mc_study' if os.path.exists('/kaggle/working') else '/content/mc_study'
for d in ['', 'manifests', 'generations', 'metrics']: os.makedirs(os.path.join(WD, d), exist_ok=True)
open(os.path.join(WD, 'config.py'), 'w').write(r'''"""
Single source of truth for the Mode-Collapse study.

Rule: no script defines its own prompt, seed, split or hyperparameter.
Everything is imported from here, and every output file records the
config hash it was produced with (see `config_fingerprint`).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

# ── Paths ────────────────────────────────────────────────────────────
WORK_DIR = os.environ.get("MC_WORK_DIR", "/kaggle/working/mc_study")
MANIFEST_PATH = os.path.join(WORK_DIR, "manifests", "splits_v1.json")
GEN_DIR = os.path.join(WORK_DIR, "generations")   # one JSONL per (model, stage, seed, testset)
METRIC_DIR = os.path.join(WORK_DIR, "metrics")
HF_RESULTS_REPO = os.environ.get("MC_HF_RESULTS_REPO", "WafaaFraih/mc-study-v1")  # private dataset repo
# New LoRA adapter repos are PUBLIC (private storage quota exhausted; adapters are released anyway).
ADAPTER_PRIVATE = os.environ.get("MC_ADAPTER_PRIVATE", "0") == "1"

# ── Data ─────────────────────────────────────────────────────────────
ROCO_ID = "eltorio/ROCO-radiology"
# MultiCaRe: fill in the exact HF id you loaded before. The paper must cite:
#   Nievas Offidani & Delrieux (2023), Data in Brief, doi:10.1016/j.dib.2023.110008
MULTICARE_ID: str | None = os.environ.get("MC_MULTICARE_ID")  # e.g. "<user>/<dataset>"

N_TRAIN, N_VAL, N_TEST = 2100, 450, 300     # train/val drawn from ROCO *train*, test from ROCO *test*
N_MONITOR = 30                              # fixed val subset for the in-training diversity monitor
MIN_CAPTION_WORDS = 3                       # captions shorter than this are dropped (documented filter)

# ── Seeds ────────────────────────────────────────────────────────────
DATA_SEED = 3407                            # fixed forever: defines the splits
TRAIN_SEEDS = (3407, 42, 1234)              # 3 training seeds for variance estimates

# ── Unified prompt (identical for ZS and FT, all chat models) ────────
PROMPT = (
    "You are an expert radiologist reviewing a medical image. Write ONE concise clinical "
    "caption that includes: the imaging modality, the anatomical region shown, and any "
    "clinically significant finding visible in the image. Write only the caption itself, "
    "with no extra commentary."
)
PALIGEMMA_ZS_PREFIX = "caption en"          # native protocol, ZS only (disclosed in paper)

# Prompt the legacy GRPO adapter (<legacy-adapter-not-used-in-this-study>) was trained with.
# Used ONLY for the preliminary evaluation of that adapter; not part of the fingerprint.
LEGACY_GRPO_ADAPTER = "<legacy-adapter-not-used-in-this-study>"
LEGACY_TAGS = ("<CAPTION>", "</CAPTION>")
LEGACY_GRPO_PROMPT = (
    "You are an expert radiographer. Describe accurately what you see in this image. "
    f"Provide your caption between {LEGACY_TAGS[0]} and {LEGACY_TAGS[1]}."
)

# ── Models ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    params_b: float
    instruction_tuned: bool

# ⚠ Confirm these are the exact checkpoints used before (pt vs mix, etc.)
MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("paligemma3b",  "google/paligemma-3b-pt-224",              3.0,  False),
    ModelSpec("llava15_7b",   "llava-hf/llava-1.5-7b-hf",                7.0,  True),
    ModelSpec("llama32v_11b", "unsloth/Llama-3.2-11B-Vision-Instruct",   11.0, True),
    ModelSpec("qwen2vl_7b",   "unsloth/Qwen2-VL-7B-Instruct",            7.0,  True),
    ModelSpec("llavanext_7b", "llava-hf/llava-v1.6-mistral-7b-hf",       7.0,  True),
    ModelSpec("qwen3vl_8b",   "unsloth/Qwen3-VL-8B-Instruct",            8.0,  True),   # SFT vs GRPO arm
]}

# ── Fine-tuning recipe (identical across models) ─────────────────────
@dataclass(frozen=True)
class TrainConfig:
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    finetune_vision_layers: bool = False
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True
    epochs: int = 3
    lr: float = 5e-5
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.01
    per_device_batch_size: int = 2
    grad_accum: int = 4
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    monitor_every_steps: int = 50           # log-only by default: we want the full collapse curve
    monitor_stop_threshold: float | None = None   # set e.g. 0.30 only for the "early-stop" arm

TRAIN = TrainConfig()

# Sequence cap per architecture, chosen so NO sample is truncated (not a learning
# hyperparameter). LLaVA-NeXT "anyres" tiling yields up to ~2.9k visual tokens/image.
MAX_SEQ_OVERRIDE = {"llavanext_7b": 4096}

# ── Generation (identical everywhere) ────────────────────────────────
@dataclass(frozen=True)
class GenConfig:
    max_new_tokens: int = 128
    do_sample: bool = False                 # greedy
    num_beams: int = 1
    repetition_penalty: float = 1.0         # untouched on purpose: we measure the model, not the decoder

GEN = GenConfig()

# ── Evaluation ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class EvalConfig:
    bertscore_general: str = "roberta-large"   # ONE general backbone for every table
    bertscore_biomed: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    bertscore_biomed_layers: int = 12
    biolord: str = "FremyCompany/BioLORD-2023"  # used as sentence-embedding cosine, not BERTScore
    near_dup_jaccard: float = 0.7
    subsample_frac: float = 0.8
    n_resamples: int = 1000

EVAL = EvalConfig()


def config_fingerprint() -> str:
    """Short hash of everything that affects results. Stored in every output row."""
    blob = json.dumps({
        "prompt": PROMPT, "data_seed": DATA_SEED,
        "splits": [N_TRAIN, N_VAL, N_TEST, N_MONITOR, MIN_CAPTION_WORDS],
        "train": asdict(TRAIN), "gen": asdict(GEN), "eval": asdict(EVAL),
        "models": {k: asdict(v) for k, v in MODELS.items()},
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
''')
open(os.path.join(WD, 'data.py'), 'w').write(r'''"""
Frozen data splits.

build_manifest() is run ONCE. It writes the exact row indices of every split,
the dataset revision (commit sha) and a hash of the captions, so every later
script loads *exactly* the same images, and a reviewer can reproduce them.

Leakage guards (both ROCO and MultiCaRe come from PubMed Central OA, so overlap
is a real risk, not a theoretical one):
  1. ROCO test captions that appear verbatim in ROCO train are removed.
  2. MultiCaRe test captions that appear in ROCO train are removed.
  3. Optional perceptual-hash check of test images against train images.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

import config as C


def norm_caption(t: str) -> str:
    return " ".join(re.findall(r"\w+", str(t).lower()))


def _caption_hash(caps: list[str]) -> str:
    return hashlib.sha256("\n".join(caps).encode()).hexdigest()[:16]


def _revision(ds_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(ds_id).sha
    except Exception:
        return None


def _valid(caps: list[str]) -> np.ndarray:
    return np.array([len(norm_caption(c).split()) >= C.MIN_CAPTION_WORDS for c in caps])


def build_manifest(multicare_split: str = "train", phash: bool = False) -> dict:
    from datasets import load_dataset

    rng = np.random.default_rng(C.DATA_SEED)
    roco_tr = load_dataset(C.ROCO_ID, split="train")
    roco_te = load_dataset(C.ROCO_ID, split="test")

    tr_caps = roco_tr["caption"]          # column access does not decode images
    te_caps = roco_te["caption"]

    # train / val / monitor from ROCO train
    tr_idx = np.flatnonzero(_valid(tr_caps))
    tr_idx = rng.permutation(tr_idx)[: C.N_TRAIN + C.N_VAL]
    train_idx, val_idx = tr_idx[: C.N_TRAIN], tr_idx[C.N_TRAIN:]
    monitor_idx = val_idx[: C.N_MONITOR]
    train_set = {norm_caption(tr_caps[i]) for i in train_idx}

    # test from ROCO test, with leakage filter
    te_valid = _valid(te_caps)
    te_leak = np.array([norm_caption(c) in train_set for c in te_caps])
    te_ok = te_valid & ~te_leak
    test_idx = rng.permutation(np.flatnonzero(te_ok))[: C.N_TEST]

    manifest = {
        "fingerprint": C.config_fingerprint(),
        "roco": {
            "id": C.ROCO_ID, "revision": _revision(C.ROCO_ID),
            "train": train_idx.tolist(), "val": val_idx.tolist(),
            "monitor": monitor_idx.tolist(), "test": test_idx.tolist(),
            "hash_train": _caption_hash([tr_caps[i] for i in train_idx]),
            "hash_test": _caption_hash([te_caps[i] for i in test_idx]),
            "n_test_pool": len(te_caps),
            "n_test_removed_short": int((~te_valid).sum()),
            "n_test_removed_leakage": int((te_valid & te_leak).sum()),
        },
    }

    if C.MULTICARE_ID:
        mc = load_dataset(C.MULTICARE_ID, split=multicare_split)
        cap_col = "caption" if "caption" in mc.column_names else mc.column_names[-1]
        mc_caps = mc[cap_col]
        ok = _valid(mc_caps) & np.array([norm_caption(c) not in train_set for c in mc_caps])
        mc_idx = rng.permutation(np.flatnonzero(ok))[: C.N_TEST]
        manifest["multicare"] = {
            "id": C.MULTICARE_ID, "revision": _revision(C.MULTICARE_ID),
            "split": multicare_split, "caption_col": cap_col, "test": mc_idx.tolist(),
            "hash_test": _caption_hash([mc_caps[i] for i in mc_idx]),
            "n_removed_leakage": int((~ok).sum()),
        }

    if phash:
        manifest["phash_overlap"] = _phash_overlap(roco_tr, train_idx, roco_te, test_idx)

    os.makedirs(os.path.dirname(C.MANIFEST_PATH), exist_ok=True)
    with open(C.MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _phash_overlap(tr_ds, tr_idx, te_ds, te_idx, max_dist: int = 4) -> dict:
    """Near-identical images between test and train (perceptual hash, Hamming <= max_dist)."""
    import imagehash
    tr_h = [imagehash.phash(tr_ds[int(i)]["image"].convert("L")) for i in tr_idx]
    hits = []
    for j in te_idx:
        h = imagehash.phash(te_ds[int(j)]["image"].convert("L"))
        if min(h - t for t in tr_h) <= max_dist:
            hits.append(int(j))
    return {"n_test_near_identical_to_train": len(hits), "indices": hits}


def load_split(name: str, testset: str = "roco"):
    """Returns (dataset_subset, captions). name in {train, val, monitor, test}."""
    from datasets import load_dataset
    with open(C.MANIFEST_PATH) as f:
        m = json.load(f)
    if testset == "roco":
        split = "test" if name == "test" else "train"
        ds = load_dataset(C.ROCO_ID, split=split, revision=m["roco"]["revision"])
        sub = ds.select(m["roco"][name])
        caps = sub["caption"]
        key = "hash_test" if name == "test" else ("hash_train" if name == "train" else None)
        if key and _caption_hash(caps) != m["roco"][key]:
            raise RuntimeError(f"Split '{name}' does not match manifest hash — data changed.")
        return sub, caps
    mm = m["multicare"]
    ds = load_dataset(mm["id"], split=mm["split"], revision=mm["revision"])
    sub = ds.select(mm["test"])
    caps = sub[mm["caption_col"]]
    if _caption_hash(caps) != mm["hash_test"]:
        raise RuntimeError("MultiCaRe test does not match manifest hash.")
    return sub, caps
''')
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
open(os.path.join(WD, 'generate.py'), 'w').write(r'''"""
Unified inference. One function, every model, every stage.

Guarantees:
  * decodes ONLY newly generated tokens (the old "and" bug cannot recur)
  * greedy, identical GenConfig for all runs
  * resumable: re-running skips sample_ids already in the JSONL
  * every row stores the config fingerprint, prompt, adapter and token counts
  * raw text is stored untouched; `caption` is only .strip()-ed (plus tag
    extraction for runs trained with <CAPTION> tags)
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time

import config as C


def out_path(model_key: str, stage: str, testset: str, seed: int | None) -> str:
    s = f"s{seed}" if seed is not None else "sNA"
    return os.path.join(C.GEN_DIR, f"{model_key}__{stage}__{s}__{testset}.jsonl")


NATIVE_STAGE = "sftnative"   # PaliGemma, response-only loss, trained AND evaluated with the native prefix


def prompt_for(model_key: str, stage: str) -> str:
    if stage == "grpo_legacy":
        return C.LEGACY_GRPO_PROMPT
    if model_key == "paligemma3b" and stage in ("zs", NATIVE_STAGE):
        return C.PALIGEMMA_ZS_PREFIX   # native task prefix (zero-shot, and the native-prefix fine-tuning control)
    return C.PROMPT


def train_image_size(model):
    """Same rule UnslothVisionDataCollator(resize="min") uses to pick the training size."""
    vc = getattr(getattr(model, "config", None), "vision_config", None)
    size = getattr(vc, "image_size", None)
    if isinstance(size, (list, tuple)):
        size = tuple(int(x) for x in size) if len(size) else None
    return size or 512


def resize_like_unsloth(image, size):
    """Exact replica of UnslothVisionDataCollator._resize_images_inplace with its defaults
    (resize_dimension=0 -> width, snap_to_patch_size=False, LANCZOS), so evaluation sees the
    same pixels as training."""
    if size is None:
        return image
    from PIL import Image
    if isinstance(size, tuple):
        return image.resize(size, Image.LANCZOS)
    w, h = image.size
    if w > size:
        new_w = max(1, (w * size + w // 2) // w)
        new_h = max(1, (h * size + w // 2) // w)
        image = image.resize((new_w, new_h), Image.LANCZOS)
    return image


def build_inputs(model_key: str, stage: str, tokenizer, image, image_size=None):
    image = image.convert("RGB")
    if model_key != "paligemma3b":            # PaliGemma uses our own collator: no pre-resize
        image = resize_like_unsloth(image, image_size)
    text = prompt_for(model_key, stage)
    if model_key == "paligemma3b":
        # ⚠ FT eval must use the SAME text format PaliGemma was trained with.
        return tokenizer(images=image, text="<image>" + text, return_tensors="pt")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    chat = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    return tokenizer(images=image, text=chat, add_special_tokens=False, return_tensors="pt")


def extract_caption(raw: str, tags: tuple[str, str] | None = None) -> str:
    raw = raw.strip()
    if tags:
        found = re.findall(re.escape(tags[0]) + r"(.*?)" + re.escape(tags[1]), raw, re.DOTALL)
        if found:
            return found[-1].strip()
    return raw


def load_model(model_key: str, adapter: str | None = None):
    from unsloth import FastVisionModel
    model, tok = FastVisionModel.from_pretrained(
        adapter or C.MODELS[model_key].hf_id,
        load_in_4bit=C.TRAIN.load_in_4bit,
        max_seq_length=C.TRAIN.max_seq_length,
        device_map={"": 0},          # everything on cuda:0 — env var alone was not respected
    )
    FastVisionModel.for_inference(model)
    model.eval()
    return model, tok


def _purge_errors(path: str) -> int:
    """Drop failed rows so they are retried on resume. Returns how many were dropped."""
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    keep = [r for r in rows if not r.get("error")]
    if len(keep) != len(rows):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    return len(rows) - len(keep)


def _done_ids(path: str) -> set[int]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(l)["sample_id"] for l in f if l.strip()}


def _no_grad():
    try:
        import torch
        return torch.inference_mode()
    except ImportError:
        return contextlib.nullcontext()


def run_generation(model_key: str, stage: str, subset, references, *, testset: str = "roco",
                   adapter: str | None = None, seed: int | None = None, limit: int | None = None,
                   tags: tuple[str, str] | None = None, model=None, tokenizer=None,
                   device: str = "cuda", on_checkpoint=None, checkpoint_every: int = 25,
                   fail_fast: int = 3) -> str:
    """Generate captions for `subset` (a datasets.Dataset slice from data.load_split)."""
    os.makedirs(C.GEN_DIR, exist_ok=True)
    path = out_path(model_key, stage, testset, seed)
    purged = _purge_errors(path)
    if purged:
        print(f"  ↻ {purged} failed rows removed, will be retried")
    done = _done_ids(path)
    n = len(subset) if limit is None else min(limit, len(subset))
    todo = [i for i in range(n) if i not in done]
    print(f"[{model_key}/{stage}/{testset}] {len(done)} done, {len(todo)} to go → {path}")
    if not todo:
        return path

    if model is None:
        model, tokenizer = load_model(model_key, adapter)

    img_size = None if model_key == "paligemma3b" else train_image_size(model)
    print(f"  eval image pre-resize: {img_size}")
    fp, prompt = C.config_fingerprint(), prompt_for(model_key, stage)
    phash = hashlib.sha256(prompt.encode()).hexdigest()[:8]
    t0, n_err = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for k, i in enumerate(todo, 1):
            row = {"sample_id": i, "model": model_key, "stage": stage, "testset": testset,
                   "adapter": adapter, "seed": seed, "fingerprint": fp, "prompt_hash": phash,
                   "image_size": list(img_size) if isinstance(img_size, tuple) else img_size,
                   "reference": references[i]}
            try:
                inputs = build_inputs(model_key, stage, tokenizer, subset[i]["image"], img_size).to(device)
                n_in = inputs["input_ids"].shape[1]
                with _no_grad():
                    out = model.generate(**inputs, max_new_tokens=C.GEN.max_new_tokens,
                                         do_sample=C.GEN.do_sample, num_beams=C.GEN.num_beams,
                                         repetition_penalty=C.GEN.repetition_penalty, use_cache=True)
                new = out[0][n_in:]
                raw = tokenizer.decode(new, skip_special_tokens=True)
                row.update(raw=raw, generated=extract_caption(raw, tags), n_new_tokens=int(len(new)),
                           tag_found=(bool(re.search(re.escape(tags[0]) + r".*?" + re.escape(tags[1]), raw, re.DOTALL))
                                      if tags else None),
                           hit_max_tokens=int(len(new)) >= C.GEN.max_new_tokens, error=None)
            except Exception as e:  # never silently lose a sample: record the failure
                row.update(raw="", generated="", n_new_tokens=0, hit_max_tokens=False,
                           error=f"{type(e).__name__}: {str(e)[:200]}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n_err += bool(row["error"])
            if k == fail_fast and n_err == k:
                raise RuntimeError(f"first {k} samples all failed, aborting: {row['error']}")
            if k <= 3 or k % 25 == 0:
                rate = (time.time() - t0) / k
                print(f"  {k}/{len(todo)} ({rate:.1f}s/img) [{i}] {row['generated'][:90]!r}"
                      + (f"  ERROR {row['error']}" if row["error"] else ""))
            if on_checkpoint and k % checkpoint_every == 0:
                on_checkpoint(path)
    if on_checkpoint:
        on_checkpoint(path)
    return path


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows.sort(key=lambda r: r["sample_id"])
    ids = [r["sample_id"] for r in rows]
    assert len(ids) == len(set(ids)), f"duplicate sample_ids in {path}"
    return rows
''')

os.environ['MC_WORK_DIR'] = WD; sys.path.insert(0, WD)
from huggingface_hub import login, hf_hub_download, HfApi
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')
login(token=HF_TOKEN)
import unsloth  # لازم قبل transformers
import transformers; print('ENV: unsloth', unsloth.__version__, '| transformers', transformers.__version__)
assert transformers.__version__ == '5.16.1', 'لازم Transformers 5.16.1 زي nucleus seed 1 — شغّلي خلية 1 وبعدين Restart'
import io, gc, torch
import numpy as np
import pandas as pd, config as C, data, generate as G
from PIL import Image
api = HfApi(); USER = api.whoami()['name']
hf_hub_download(C.HF_RESULTS_REPO, 'manifests/splits_v1.json', repo_type='dataset', local_dir=WD)
man = json.load(open(C.MANIFEST_PATH)); assert man['fingerprint'] == C.config_fingerprint(), 'config mismatch'
gpu = torch.cuda.get_device_name(0); print('GPU:', gpu, '| user', USER)
assert 'T4' in gpu, 'لازم GPU T4 عشان التجارب تفضل متطابقة'

# ═════ Ensemble v2 — A) candidate generation ═════
PART = 1          # ← 1–4 PaliGemma/Qwen2-VL/Qwen3-VL/Llama · 5 LLaVA×2 · 6–9 نفس الأربعة على الـtest الجديد · 10 LLaVA×2 على الـtest الجديد
VAL_IDS = list(range(30, 330))            # 300 validation images; the 30 monitor images are excluded
FT_STAGE = lambda m: 'sft' if m == 'paligemma3b' else 'sftresp'   # PaliGemma s3407 response-only = legacy stage name
DEC = {'greedy': dict(do_sample=False, num_beams=1, sample_seed=None),
       'beam3': dict(do_sample=False, num_beams=3, sample_seed=None),
       **{f'nuc{s}': dict(do_sample=True, top_p=0.9, temperature=0.7, num_beams=1, sample_seed=s) for s in (1, 2, 3)}}
if PART in (1, 2, 3, 4):
    MODELS_RUN = [{1: 'paligemma3b', 2: 'qwen2vl_7b', 3: 'qwen3vl_8b', 4: 'llama32v_11b'}[PART]]
    PLAN_JOBS = [('rocoval300', ['greedy', 'beam3', 'nuc1', 'nuc2', 'nuc3']), ('multicare', ['beam3', 'nuc1', 'nuc2', 'nuc3'])]
elif PART == 5:
    MODELS_RUN = ['llava15_7b', 'llavanext_7b']
    PLAN_JOBS = [('rocoval300', ['greedy'])]
elif PART in (6, 7, 8, 9):
    MODELS_RUN = [{6: 'paligemma3b', 7: 'qwen2vl_7b', 8: 'qwen3vl_8b', 9: 'llama32v_11b'}[PART]]
    PLAN_JOBS = [('rocotest2', ['greedy', 'beam3', 'nuc1', 'nuc2', 'nuc3'])]
else:
    MODELS_RUN = ['llava15_7b', 'llavanext_7b']
    PLAN_JOBS = [('rocotest2', ['greedy'])]


def build_or_load_test2():
    """Fresh ROCO test split for ensemble v2 (never used before): same filters as the original test split
    (>= 3 words, no caption identical to a training caption), excluding the original 300 test images and any
    image whose caption equals an original test caption. Deterministic (seed DATA_SEED + 2); frozen on HF."""
    from datasets import load_dataset
    name = 'manifests/rocotest2_v1.json'
    files = set(api.list_repo_files(C.HF_RESULTS_REPO, repo_type='dataset'))
    rev = man['roco']['revision']
    if name in files:
        t2 = json.load(open(hf_hub_download(C.HF_RESULTS_REPO, name, repo_type='dataset', local_dir=WD, force_download=True)))
    else:
        roco_tr = load_dataset(C.ROCO_ID, split='train', revision=rev); roco_te = load_dataset(C.ROCO_ID, split='test', revision=rev)
        tr_caps, te_caps = roco_tr['caption'], roco_te['caption']
        train_set = {data.norm_caption(tr_caps[i]) for i in man['roco']['train']}
        old = set(man['roco']['test']); old_caps = {data.norm_caption(te_caps[i]) for i in old}
        ok = [i for i, c in enumerate(te_caps) if len(data.norm_caption(c).split()) >= C.MIN_CAPTION_WORDS
              and data.norm_caption(c) not in train_set and i not in old and data.norm_caption(c) not in old_caps]
        idx = [int(i) for i in np.random.default_rng(C.DATA_SEED + 2).permutation(ok)[:300]]
        t2 = {'id': C.ROCO_ID, 'revision': rev, 'test2': idx, 'hash_test2': data._caption_hash([te_caps[i] for i in idx]),
              'rule': 'ROCO test pool, >=3 words, no train-caption leakage, disjoint from original test (indices and captions), seed DATA_SEED+2',
              'created': time.strftime('%Y-%m-%d %H:%M:%S')}
        p_ = os.path.join(WD, name); os.makedirs(os.path.dirname(p_), exist_ok=True); json.dump(t2, open(p_, 'w'))
        try: api.upload_file(path_or_fileobj=p_, path_in_repo=name, repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
        except Exception as e: print('  [manifest upload skipped]', type(e).__name__)
    ds = load_dataset(C.ROCO_ID, split='test', revision=rev).select(t2['test2'])
    caps = ds['caption']; assert data._caption_hash(caps) == t2['hash_test2'], 'test2 split changed'
    assert not set(t2['test2']) & set(man['roco']['test']), 'test2 overlaps the original test split'
    return ds, list(caps)

# data
import time
val_ds, val_caps = data.load_split('val')
VAL_IMG = [val_ds[i]['image'] for i in VAL_IDS]; VAL_REF = [val_caps[i] for i in VAL_IDS]
mc_man = json.load(open(hf_hub_download(C.HF_RESULTS_REPO, 'manifests/multicare_v1.json', repo_type='dataset', local_dir=WD)))
mc = pd.read_parquet(hf_hub_download(C.HF_RESULTS_REPO, 'multicare/test_v1.parquet', repo_type='dataset', local_dir=WD))
MC_REF = mc['caption'].tolist()
assert data._caption_hash(MC_REF) == mc_man['hash_test'] and len(MC_REF) == 300, 'MultiCaRe split changed'
MC_IMG = [Image.open(io.BytesIO(b)) for b in mc['image']]
SPLITS = {'rocoval300': (VAL_IMG, VAL_REF, VAL_IDS), 'multicare': (MC_IMG, MC_REF, list(range(300)))}
if any(t == 'rocotest2' for t, _ in PLAN_JOBS):
    t2_ds, t2_caps = build_or_load_test2()
    SPLITS['rocotest2'] = ([t2_ds[k]['image'] for k in range(300)], t2_caps, list(range(300)))
print(f'PART {PART}: {MODELS_RUN} | jobs {PLAN_JOBS}')

def push(path):
    try: api.upload_file(path_or_fileobj=path, path_in_repo='generations/' + os.path.basename(path), repo_id=C.HF_RESULTS_REPO, repo_type='dataset')
    except Exception as e: print('  [backup skipped]', type(e).__name__)

def run_job(model_key, model, tok, adapter, testset, dec):
    import time
    kw = DEC[dec]; base = FT_STAGE(model_key)
    stage = base if dec == 'greedy' else f'{base}-{dec}'
    imgs, refs_, ids = SPLITS[testset]
    path = G.out_path(model_key, stage, testset, 3407); name = 'generations/' + os.path.basename(path)
    if name in ON_HF and not os.path.exists(path):
        hf_hub_download(C.HF_RESULTS_REPO, name, repo_type='dataset', local_dir=WD, force_download=True)
    G._purge_errors(path); done = G._done_ids(path)
    todo = [k for k in range(len(refs_)) if k not in done]
    print(f'\n══ {model_key} / {stage} / {testset}: {len(done)} done, {len(todo)} to go')
    if not todo: return path
    img_size = None if model_key == 'paligemma3b' else G.train_image_size(model)
    t0 = time.time()
    with open(path, 'a', encoding='utf-8') as f:
        for n, k in enumerate(todo, 1):
            row = {'sample_id': k, 'dataset_index': ids[k], 'model': model_key, 'stage': stage, 'base_stage': base, 'decoder': dec,
                   'decode_kwargs': kw, 'testset': testset, 'adapter': adapter, 'seed': 3407, 'fingerprint': C.config_fingerprint(),
                   'image_size': list(img_size) if isinstance(img_size, tuple) else img_size, 'reference': refs_[k]}
            try:
                inputs = G.build_inputs(model_key, base, tok, imgs[k], img_size).to('cuda')
                n_in = inputs['input_ids'].shape[1]
                gen = dict(max_new_tokens=C.GEN.max_new_tokens, repetition_penalty=1.0, use_cache=True,
                           do_sample=kw['do_sample'], num_beams=kw['num_beams'])
                if kw['do_sample']:
                    gen.update(top_p=kw['top_p'], temperature=kw['temperature'], top_k=0)
                    torch.manual_seed(kw['sample_seed'] * 100003 + ids[k] + {'rocoval300': 500000, 'rocotest2': 900000}.get(testset, 0))
                with torch.inference_mode():
                    out = model.generate(**inputs, **gen)
                new = out[0][n_in:]; raw = tok.decode(new, skip_special_tokens=True)
                row.update(raw=raw, generated=raw.strip(), n_new_tokens=int(len(new)),
                           hit_max_tokens=int(len(new)) >= C.GEN.max_new_tokens, error=None)
            except Exception as e:
                row.update(raw='', generated='', n_new_tokens=0, hit_max_tokens=False, error=f'{type(e).__name__}: {str(e)[:200]}')
            f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush()
            if n <= 2 or n % 25 == 0:
                print(f'  {n}/{len(todo)} ({(time.time() - t0) / n:.1f}s/img) [{k}] {row["generated"][:80]!r}' + (f'  ERROR {row["error"]}' if row['error'] else ''))
            if n % 25 == 0: push(path)
    push(path)
    rows_ = G.read_jsonl(path); bad = [r['sample_id'] for r in rows_ if r.get('error')]
    print(f'  ✔ {stage}/{testset}: {len(rows_)} rows, errors {len(bad)}')
    return path

ON_HF = set(api.list_repo_files(C.HF_RESULTS_REPO, repo_type='dataset'))
for mk in MODELS_RUN:
    adapter = f'WafaaFraih/mc-{mk}-{FT_STAGE(mk)}-s3407'
    assert 'adapter_config.json' in set(api.list_repo_files(adapter)), f'adapter not found: {adapter}'
    print(f'\n━━━━ {mk} ← {adapter}')
    model, tok = G.load_model(mk, adapter=adapter)
    for testset, decs in PLAN_JOBS:
        for dec in decs:
            run_job(mk, model, tok, adapter, testset, dec)
    del model, tok; gc.collect(); torch.cuda.empty_cache()
print(f'\n✅✅ Ensemble v2 / A — PART {PART} done — ابعتيلي آخر 40 سطر')
