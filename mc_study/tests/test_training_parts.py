import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


class State:
    def __init__(self, step, hist=None): self.global_step, self.log_history = step, hist or []

class Control:
    should_training_stop = False


def _monitor(tmp_path, captions_by_call, thr=None):
    from monitor import DiversityMonitor
    it = iter(captions_by_call)
    return DiversityMonitor(lambda: next(it), every=50, log_path=str(tmp_path / "m.jsonl"), stop_threshold=thr)


def test_monitor_logs_step0_interval_and_end(tmp_path):
    uniq = [f"ct of region {i}" for i in range(30)]
    coll = ["ct abdomen mass"] * 30
    m = _monitor(tmp_path, [uniq, uniq, coll, coll])
    c = Control()
    m.on_train_begin(None, State(0), c)
    for s in range(1, 121):
        m.on_step_end(None, State(s, [{"loss": 1.0 / s}]), c)
    m.on_train_end(None, State(120), c)
    steps = [r["step"] for r in m.records]
    assert steps == [0, 50, 100, 120]
    assert m.records[0]["exact_collapse_rate"] == 0.0
    assert m.records[2]["exact_collapse_rate"] == pytest.approx(1 - 1 / 30)
    assert m.records[2]["train_loss"] == pytest.approx(1 / 100)
    assert not c.should_training_stop                      # log-only by default


def test_monitor_stop_arm(tmp_path):
    m = _monitor(tmp_path, [["a b c"] * 30], thr=0.30)
    c = Control()
    m.on_step_end(None, State(50), c)
    assert c.should_training_stop and m.records[0]["stopped"]


def test_monitor_does_not_repeat_steps_after_resume(tmp_path):
    uniq = [f"x {i}" for i in range(30)]
    m1 = _monitor(tmp_path, [uniq, uniq])
    m1.on_train_begin(None, State(0), Control()); m1.on_step_end(None, State(50), Control())
    m2 = _monitor(tmp_path, [uniq])                       # new session, same log file
    m2.on_train_begin(None, State(50), Control())
    m2.on_step_end(None, State(50), Control())
    m2.on_step_end(None, State(100), Control())
    lines = [json.loads(l)["step"] for l in open(tmp_path / "m.jsonl")]
    assert lines == [0, 50, 100]


def test_train_and_eval_formats_match():
    import train_sft as T, generate as G, config as C
    ex = T.to_example("qwen2vl_7b", "IMG", "cap", "sftresp")
    user = ex["messages"][0]["content"]
    assert [c["type"] for c in user] == ["image", "text"]          # same order as build_inputs
    assert user[1]["text"] == G.prompt_for("qwen2vl_7b", "sftresp") == G.prompt_for("qwen2vl_7b", "sftfull") == C.PROMPT
    assert T.to_example("paligemma3b", "IMG", "cap") == {"image": "IMG", "caption": "cap"}


def test_paligemma_collator_text_matches_eval():
    import train_sft as T, generate as G
    seen = {}
    def proc(**kw): seen.update(kw); return "batch"
    T.PaliGemmaCollator(proc)([{"image": 1, "caption": "a"}, {"image": 2, "caption": "b"}])
    assert seen["text"] == ["<image>" + G.prompt_for("paligemma3b", "sftresp")] * 2
    assert seen["suffix"] == ["a", "b"]


def test_hub_retry(monkeypatch):
    import train_sft as T, time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3: raise RuntimeError("412 A commit has happened since")
        return "ok"
    assert T.hub_retry(flaky, "x") == "ok" and calls["n"] == 3
    with pytest.raises(RuntimeError):
        T.hub_retry(lambda: (_ for _ in ()).throw(RuntimeError("down")), "x", tries=2)


def test_detect_markers_for_each_template():
    import train_sft as T
    assert T.detect_markers("<|im_start|>user\n<img>hi<|im_end|>\n<|im_start|>assistant\ncap")[1] == "<|im_start|>assistant\n"
    assert T.detect_markers("<s>[INST] <image>\nhi [/INST] cap</s>") == ("[INST]", "[/INST]")
    assert T.detect_markers("USER: <image>\nhi ASSISTANT: cap") == ("USER:", "ASSISTANT:")
    with pytest.raises(ValueError):
        T.detect_markers("no markers here")


def test_verify_label_text_catches_the_old_bug():
    import train_sft as T, config as C
    cap = "Axial CT of the chest showing a spiculated nodule in the right upper lobe."
    T.verify_label_text(cap, cap, C.PROMPT, "response")                       # ok
    T.verify_label_text(C.PROMPT + " " + cap, cap, C.PROMPT, "full")          # ok
    with pytest.raises(AssertionError, match="PROMPT IS SUPERVISED"):
        T.verify_label_text(C.PROMPT + " " + cap, cap, C.PROMPT, "response")  # the legacy PaliGemma failure
    with pytest.raises(AssertionError, match="caption not in"):
        T.verify_label_text(C.PROMPT, cap, C.PROMPT, "full")


def test_paligemma_full_mask_supervises_prompt_tokens():
    import numpy as np, train_sft as T
    class Tok:
        pad_token_id = 0
        def convert_tokens_to_ids(self, t): return 9
    class Proc:
        tokenizer = Tok(); image_token_id = 9
        def __call__(self, **kw):
            ids = np.array([[9, 9, 5, 6, 7, 8, 0]])                 # image, image, prompt.., caption.., pad
            return {"input_ids": ids, "attention_mask": (ids != 0).astype(int),
                    "labels": np.array([[-100, -100, -100, -100, 7, 8, -100]])}
    resp = T.PaliGemmaCollator(Proc(), "response")([{"image": 1, "caption": "c"}])
    full = T.PaliGemmaCollator(Proc(), "full")([{"image": 1, "caption": "c"}])
    assert resp["labels"].tolist() == [[-100, -100, -100, -100, 7, 8, -100]]
    assert full["labels"].tolist() == [[-100, -100, 5, 6, 7, 8, -100]]


def test_stage_names_and_repos():
    import train_sft as T
    assert T.stage_name("response") == "sftresp" and T.stage_name("full") == "sftfull"
    assert T.adapter_repo("qwen2vl_7b", 3407, "U", "sftfull") == "U/mc-qwen2vl_7b-sftfull-s3407"


def test_legacy_resume_stage_rules():
    import train_sft as T
    assert T.resolve_stage("llama32v_11b", "full", True) == "sft"
    assert T.resolve_stage("llama32v_11b", "full", False) == "sftfull"
    assert T.resolve_stage("llama32v_11b", "response", False) == "sftresp"
    with pytest.raises(ValueError):
        T.resolve_stage("llama32v_11b", "response", True)
    with pytest.raises(ValueError):
        T.resolve_stage("paligemma3b", "full", True)


def test_template_needs_eos_detects_llava15():
    import train_sft as T
    P = T.PROBE
    assert T.template_needs_eos(f"USER: <image>\\nhi ASSISTANT: {P} ", P, ["</s>"])                    # LLaVA-1.5: missing
    assert not T.template_needs_eos(f"[INST] <image>\\nhi [/INST]{P}</s>", P, ["</s>"])               # Mistral: present
    assert not T.template_needs_eos(f"<|im_start|>assistant\\n{P}<|im_end|>\\n", P, ["<|im_end|>", "<|endoftext|>"])
    assert not T.template_needs_eos(f"...assistant<|end_header_id|>\\n\\n{P}<|eot_id|>", P, ["<|eot_id|>"])


def test_stop_token_ids_merges_sources():
    import train_sft as T
    class GC: eos_token_id = [2, 2]
    class M: generation_config = GC()
    class TK: eos_token_id = 2
    assert T.stop_token_ids(M(), TK()) == {2}
    class GC2: eos_token_id = 151645
    class M2: generation_config = GC2()
    class TK2: eos_token_id = 151643
    assert T.stop_token_ids(M2(), TK2()) == {151645, 151643}


def test_supervision_check_rejects_missing_stop_token():
    import numpy as np, train_sft as T, config as C
    cap = "Axial CT of the chest showing a spiculated nodule in the right upper lobe."
    words = cap.split()
    class TK:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(words[int(i) - 10] for i in ids if int(i) >= 10)
    ids = np.array([[10 + k for k in range(len(words))]])
    batch_nostop = {"input_ids": ids, "labels": ids.copy()}
    batch_stop = {"input_ids": np.concatenate([ids, [[2]]], 1), "labels": np.concatenate([ids, [[2]]], 1)}
    class DS:
        caps = [cap]
        def __getitem__(self, i): return None
    with pytest.raises(AssertionError, match="NO STOP TOKEN"):
        T.check_supervision(lambda ex: batch_nostop, DS(), TK(), "llava15_7b", "sftresp", "response", n=1, stop_ids={2})
    T.check_supervision(lambda ex: batch_stop, DS(), TK(), "llava15_7b", "sftresp", "response", n=1, stop_ids={2})


def test_native_prefix_stage():
    import train_sft as T, generate as G, config as C
    assert T.resolve_stage("paligemma3b", "response", False, native_prompt=True) == "sftnative"
    assert G.prompt_for("paligemma3b", "sftnative") == C.PALIGEMMA_ZS_PREFIX
    assert G.prompt_for("paligemma3b", "sftresp") == C.PROMPT
    with pytest.raises(ValueError):
        T.resolve_stage("qwen2vl_7b", "response", False, native_prompt=True)
    with pytest.raises(ValueError):
        T.resolve_stage("paligemma3b", "full", False, native_prompt=True)
