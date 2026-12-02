"""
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
