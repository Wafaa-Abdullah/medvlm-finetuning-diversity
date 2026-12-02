"""
One SFT recipe for every model (config.TRAIN), one seed per run.

Designed for free Kaggle GPUs:
  * last checkpoint is pushed to the HF adapter repo on every save, and a new
    session resumes from it automatically
  * the diversity monitor log is also pushed after every measurement
  * training and evaluation text formats are guaranteed identical because both
    go through generate.build_inputs / to_example (image first, then prompt)
"""
from __future__ import annotations

import json
import os

import config as C
import generate as G

# Loss masking is an EXPERIMENTAL FACTOR, not a detail:
#   "response": loss on caption tokens only (best practice)
#   "full":     loss on prompt + caption tokens (Unsloth collator default)
# Legacy runs saved as stage "sft": PaliGemma == response, chat models == full.
STAGES = {"response": "sftresp", "full": "sftfull"}
LEGACY_STAGE = "sft"


def stage_name(loss_mask: str) -> str:
    return STAGES[loss_mask]


def adapter_repo(model_key: str, seed: int, user: str, stage: str = "sftresp") -> str:
    return f"{user}/mc-{model_key}-{stage}-s{seed}"


def monitor_log_path(model_key: str, seed: int, stage: str = "sftresp") -> str:
    return os.path.join(C.METRIC_DIR, f"monitor__{model_key}__{stage}__s{seed}.jsonl")


# chat-template role markers, detected from the rendered template at runtime
MARKER_CANDIDATES = [
    ("<|im_start|>user\n", "<|im_start|>assistant\n"),                                       # Qwen2-VL / Qwen3-VL
    ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),  # Llama-3.2-V
    ("[INST]", "[/INST]"),                                                                     # LLaVA-NeXT (Mistral)
    ("USER:", "ASSISTANT:"),                                                                   # LLaVA-1.5
]


def detect_markers(rendered: str) -> tuple[str, str]:
    for ins, res in MARKER_CANDIDATES:
        if ins in rendered and res in rendered and rendered.index(ins) < rendered.rindex(res):
            return ins, res
    raise ValueError("no known role markers in chat template:\n" + rendered[:400])


def _alnum(t: str) -> str:
    return "".join(ch for ch in str(t).lower() if ch.isalnum())


def verify_label_text(label_text: str, caption: str, prompt: str, loss_mask: str) -> None:
    """Fail loudly if the supervised tokens are not what the loss mask promises."""
    lt, cap, pr = _alnum(label_text), _alnum(caption), _alnum(prompt)
    assert cap[:40] in lt, f"caption not in supervised tokens: {label_text[:300]!r}"
    prompt_in = pr[:40] in lt
    if loss_mask == "response":
        assert not prompt_in, f"PROMPT IS SUPERVISED in response mode: {label_text[:300]!r}"
    else:
        assert prompt_in, f"prompt not supervised in full mode: {label_text[:300]!r}"


def hub_retry(fn, what: str, tries: int = 6, wait: float = 20.0):
    """Concurrent sessions on other accounts can make a commit fail; retry with backoff."""
    import time
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            print(f"  [{what}] attempt {k}/{tries} failed: {type(e).__name__}: {str(e)[:120]}")
            if k == tries:
                raise
            time.sleep(wait * k)


PROBE = "CAPTION_PROBE_7Q"


def template_needs_eos(rendered: str, caption: str, stop_tokens) -> bool:
    """True if the chat template puts NO stop token after the assistant answer
    (LLaVA-1.5's template ends '... ASSISTANT: <caption> ' with no '</s>'), in which
    case the model never learns to stop and every caption runs to max_new_tokens."""
    tail = rendered[rendered.rindex(caption) + len(caption):]
    return not any(t and t in tail for t in stop_tokens)


def stop_token_ids(model, tk) -> set[int]:
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = set(ids if isinstance(ids, (list, tuple, set)) else [ids])
    ids.add(getattr(tk, "eos_token_id", None))
    return {int(i) for i in ids if i is not None}


def to_example(model_key: str, image, caption: str, stage: str = "sftresp") -> dict:
    """Chat models: Unsloth messages format (same order as generate.build_inputs).
    PaliGemma: raw image+caption, handled by PaliGemmaCollator."""
    if model_key == "paligemma3b":
        return {"image": image, "caption": caption}
    return {"messages": [
        {"role": "user", "content": [{"type": "image", "image": image},
                                     {"type": "text", "text": G.prompt_for(model_key, stage)}]},
        {"role": "assistant", "content": [{"type": "text", "text": caption}]},
    ]}


class LazyExamples:
    """Builds examples on access so 2,100 images are never held in RAM at once."""
    def __init__(self, model_key, subset, captions, stage="sftresp", caption_suffix: str = ""):
        self.k, self.ds, self.caps, self.stage, self.suffix = model_key, subset, captions, stage, caption_suffix

    def __len__(self):
        return len(self.caps)

    def __getitem__(self, i):
        return to_example(self.k, self.ds[int(i)]["image"].convert("RGB"), self.caps[int(i)] + self.suffix, self.stage)


class PaliGemmaCollator:
    """Same text as evaluation ("<image>" + PROMPT); caption passed as `suffix`.
    response: processor labels (caption only).  full: labels = every non-pad, non-image token."""
    def __init__(self, processor, loss_mask: str = "response", stage: str = "sftresp"):
        self.p, self.loss_mask, self.stage = processor, loss_mask, stage

    def __call__(self, examples):
        text = "<image>" + G.prompt_for("paligemma3b", self.stage)
        batch = self.p(text=[text] * len(examples), images=[e["image"] for e in examples],
                       suffix=[e["caption"] for e in examples], return_tensors="pt", padding="longest")
        if self.loss_mask == "full":
            ids = batch["input_ids"]
            labels = ids.clone() if hasattr(ids, "clone") else ids.copy()
            tk = getattr(self.p, "tokenizer", self.p)
            for tid in {getattr(tk, "pad_token_id", None), getattr(self.p, "image_token_id", None),
                        getattr(tk, "convert_tokens_to_ids", lambda x: None)("<image>")}:
                if tid is not None:
                    labels[labels == tid] = -100
            if "attention_mask" in batch:
                labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
        return batch


def _monitor_generate_fn(model, tok, model_key, monitor_ds, stage, native_monitor: bool = False):
    import torch
    from unsloth import FastVisionModel

    # legacy runs measured the monitor at native resolution; keep that for a consistent curve
    img_size = None if (model_key == "paligemma3b" or native_monitor) else G.train_image_size(model)

    def fn():
        FastVisionModel.for_inference(model)
        caps = []
        for ex in monitor_ds:
            try:
                inputs = G.build_inputs(model_key, stage, tok, ex["image"], img_size).to("cuda")
                n = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=C.GEN.max_new_tokens,
                                         do_sample=False, num_beams=1, use_cache=True)
                caps.append(tok.decode(out[0][n:], skip_special_tokens=True).strip())
            except Exception as e:
                caps.append("")
                print("   monitor sample failed:", type(e).__name__, str(e)[:100])
        FastVisionModel.for_training(model)
        model.train()
        return caps
    return fn


def check_supervision(collator, train_set, tok, model_key, stage, loss_mask, n: int = 2,
                      stop_ids: set[int] | None = None) -> list[str]:
    """Collate n real examples, decode exactly the tokens that receive loss, and verify.
    If stop_ids is given, also require that a stop token is among the supervised tokens."""
    batch = collator([train_set[i] for i in range(n)])
    tk = getattr(tok, "tokenizer", tok)
    texts = []
    for i in range(n):
        ids = batch["input_ids"][i][batch["labels"][i] != -100]
        texts.append(tk.decode(ids, skip_special_tokens=True))
        verify_label_text(texts[-1], train_set.caps[i], G.prompt_for(model_key, stage), loss_mask)
        if stop_ids is not None:
            assert any(int(x) in stop_ids for x in ids), \
                f"NO STOP TOKEN SUPERVISED (the model would never learn to stop): {texts[-1][-120:]!r}"
    print(f"✅ supervision check ({loss_mask}{', stop token' if stop_ids is not None else ''}) passed. Model is trained on:")
    for t in texts:
        print("   ▸", repr(t[:200]))
    return texts


def resolve_stage(model_key: str, loss_mask: str, legacy_stage: bool, native_prompt: bool = False) -> str:
    """legacy_stage=True resumes an interrupted pre-v2 chat-model run saved as 'sft' (= full-sequence).
    native_prompt=True (PaliGemma, response-only) trains and evaluates with the native task prefix."""
    if native_prompt:
        if model_key != "paligemma3b" or loss_mask != "response" or legacy_stage:
            raise ValueError("native-prefix control exists only for PaliGemma with loss_mask='response'")
        return G.NATIVE_STAGE
    if not legacy_stage:
        return stage_name(loss_mask)
    if model_key == "paligemma3b" or loss_mask != "full":
        raise ValueError("legacy 'sft' resume exists only for chat models with loss_mask='full'")
    return LEGACY_STAGE


def train(model_key: str, seed: int, user: str, api, loss_mask: str = "response",
          stop_threshold: float | None = None, max_steps: int | None = None, legacy_stage: bool = False,
          native_prompt: bool = False):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import data
    from monitor import DiversityMonitor

    T = C.TRAIN
    STAGE = resolve_stage(model_key, loss_mask, legacy_stage, native_prompt)
    if legacy_stage:
        print("↻ LEGACY RESUME: stage 'sft' (full-sequence), monitor at native resolution as before")
    MAX_LEN = C.MAX_SEQ_OVERRIDE.get(model_key, T.max_seq_length)
    print('max_seq_length =', MAX_LEN)
    repo = adapter_repo(model_key, seed, user, STAGE)
    out_dir = os.path.join(C.WORK_DIR, "runs", f"{model_key}__{STAGE}__s{seed}")
    os.makedirs(out_dir, exist_ok=True)
    api.create_repo(repo, private=C.ADAPTER_PRIVATE, exist_ok=True)
    if not C.ADAPTER_PRIVATE:                      # a repo created earlier as private is switched to public
        try:
            api.update_repo_settings(repo, private=False)
        except AttributeError:
            api.update_repo_visibility(repo, private=False)
        except Exception as e:
            print('  [visibility unchanged]', type(e).__name__, str(e)[:120])
    print('adapter repo:', repo, '(private)' if C.ADAPTER_PRIVATE else '(public)')

    # ── resume from HF if a previous session died ──
    resume = None
    try:
        snapshot_download(repo, allow_patterns=["last-checkpoint/*"], local_dir=out_dir)
        state_file = os.path.join(out_dir, "last-checkpoint", "trainer_state.json")
        if os.path.exists(state_file):
            resume = os.path.join(out_dir, "last-checkpoint")
            done_steps = json.load(open(state_file)).get("global_step", 0)
            total = -(-C.N_TRAIN // (T.per_device_batch_size * T.grad_accum)) * T.epochs
            print(f"↻ resuming from {resume} (step {done_steps}/{total})")
            if done_steps >= total:
                print("\n" + "⚠" * 30 + f"\n⚠ THIS RUN ALREADY FINISHED: {repo}\n"
                      f"⚠ Nothing will be trained. Did you mean a different LOSS_MASK or SEED?\n" + "⚠" * 30 + "\n")
    except Exception:
        pass
    mlog = monitor_log_path(model_key, seed, STAGE)
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(C.HF_RESULTS_REPO, "metrics/" + os.path.basename(mlog), repo_type="dataset",
                        local_dir=C.WORK_DIR)
    except Exception:
        pass

    # ── model ──
    model, tok = FastVisionModel.from_pretrained(
        C.MODELS[model_key].hf_id, load_in_4bit=T.load_in_4bit, max_seq_length=MAX_LEN,
        use_gradient_checkpointing="unsloth", device_map={"": 0})
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=T.finetune_vision_layers,
        finetune_language_layers=T.finetune_language_layers,
        finetune_attention_modules=T.finetune_attention_modules,
        finetune_mlp_modules=T.finetune_mlp_modules,
        r=T.lora_r, lora_alpha=T.lora_alpha, lora_dropout=T.lora_dropout,
        bias="none", random_state=seed, use_rslora=False)
    FastVisionModel.for_training(model)

    # ── data ──
    train_ds, train_caps = data.load_split("train")
    mon_ds, _ = data.load_split("monitor")
    tk = getattr(tok, "tokenizer", tok)
    stop_ids = stop_token_ids(model, tk)
    append_eos = False
    if model_key != "paligemma3b" and not legacy_stage:
        probe = to_example(model_key, train_ds[0]["image"].convert("RGB"), PROBE, STAGE)
        rendered = tok.apply_chat_template(probe["messages"], tokenize=False)
        append_eos = template_needs_eos(rendered, PROBE, [tk.convert_ids_to_tokens(i) for i in stop_ids])
        if append_eos:
            print(f"⚠ chat template adds no stop token after the answer → appending {tk.eos_token!r} to every caption")
    elif legacy_stage:
        print("↻ legacy run: stop-token handling left exactly as the library default (not checked)")
    train_set = LazyExamples(model_key, train_ds, train_caps, STAGE, tk.eos_token if append_eos else "")
    if model_key == "paligemma3b":
        collator = PaliGemmaCollator(tok, loss_mask, STAGE)
    else:
        kw = {}
        if loss_mask == "response":
            rendered = tok.apply_chat_template(train_set[0]["messages"], tokenize=False)
            ins, res = detect_markers(rendered)
            kw = dict(train_on_responses_only=True, instruction_part=ins, response_part=res)
            print(f"role markers: {ins!r} / {res!r}")
        collator = UnslothVisionDataCollator(model, tok, **kw)
        exp = G.train_image_size(model)
        got = getattr(collator, "image_size", exp)
        assert got == exp, f"collator resizes to {got}, evaluation would use {exp}"
        print(f"train/eval image pre-resize: {exp}")
        if loss_mask == "response":   # document what the library DEFAULT (legacy runs) supervises
            try:
                check_supervision(UnslothVisionDataCollator(model, tok), train_set, tok, model_key, STAGE, "full")
                print("   ↳ confirmed: library-default collator supervises the prompt (= legacy 'sft' runs)")
            except AssertionError as e:
                print("   ↳ ⚠ library-default collator does NOT match 'full':", str(e)[:200])
    check_supervision(collator, train_set, tok, model_key, STAGE, loss_mask,
                      stop_ids=None if legacy_stage else stop_ids)   # fail BEFORE spending GPU hours

    # ── callbacks ──
    def push_monitor(_rec):
        try:
            api.upload_file(path_or_fileobj=mlog, path_in_repo="metrics/" + os.path.basename(mlog),
                            repo_id=C.HF_RESULTS_REPO, repo_type="dataset")
        except Exception as e:
            print("  [monitor backup skipped]", type(e).__name__)

    class PushCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            try:
                api.upload_folder(folder_path=ckpt, path_in_repo="last-checkpoint", repo_id=repo,
                                  delete_patterns=["last-checkpoint/*"])
                print(f"  ☁ checkpoint {state.global_step} → {repo}")
            except Exception as e:
                print("  [checkpoint backup skipped]", type(e).__name__)

    monitor = DiversityMonitor(_monitor_generate_fn(model, tok, model_key, mon_ds, STAGE, native_monitor=legacy_stage),
                               every=T.monitor_every_steps, log_path=mlog,
                               stop_threshold=stop_threshold, on_record=push_monitor)

    bf16 = torch.cuda.is_bf16_supported()
    args = SFTConfig(
        output_dir=out_dir, seed=seed, data_seed=seed,
        per_device_train_batch_size=T.per_device_batch_size, gradient_accumulation_steps=T.grad_accum,
        num_train_epochs=T.epochs, max_steps=max_steps or -1,
        learning_rate=T.lr, lr_scheduler_type=T.lr_scheduler, weight_decay=T.weight_decay,
        warmup_ratio=0.03, optim="adamw_8bit", fp16=not bf16, bf16=bf16,
        logging_steps=10, save_strategy="steps", save_steps=T.monitor_every_steps, save_total_limit=1,
        report_to="none", remove_unused_columns=False, dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True}, max_length=MAX_LEN,
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(model=model, tokenizer=tok, data_collator=collator, train_dataset=train_set,
                         args=args, callbacks=[monitor, PushCheckpoint()])
    trainer.train(resume_from_checkpoint=resume)

    # ── save final adapter locally FIRST, then push with retries ──
    final_dir = os.path.join(out_dir, "final_adapter")
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    hist = os.path.join(C.METRIC_DIR, f"train_history__{model_key}__{STAGE}__s{seed}.json")
    trainer.state.log_history.append({"meta": {"loss_mask": loss_mask, "native_prompt": native_prompt, "max_seq_length": MAX_LEN, "legacy_stage": legacy_stage, "append_eos": append_eos,
                                                "fingerprint": C.config_fingerprint()}})
    with open(hist, "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    hub_retry(lambda: api.upload_folder(folder_path=final_dir, repo_id=repo,
                                        commit_message=f"final adapter seed {seed}"), "adapter push")
    hub_retry(lambda: api.upload_file(path_or_fileobj=hist, path_in_repo="metrics/" + os.path.basename(hist),
                                      repo_id=C.HF_RESULTS_REPO, repo_type="dataset"), "history push")
    print("✅ adapter →", repo)
    return model, tok, repo, STAGE
