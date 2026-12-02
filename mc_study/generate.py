"""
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
