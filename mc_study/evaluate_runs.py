"""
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
                                        ("sftresp", "sftfull_noeos"), ("sftnative", "sftresp")),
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
