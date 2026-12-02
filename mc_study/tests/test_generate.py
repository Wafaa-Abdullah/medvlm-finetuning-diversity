import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

VOCAB = {}  # word <-> id


def _ids(text):
    return [VOCAB.setdefault(w, len(VOCAB)) for w in text.split()]


class Inputs(dict):
    def to(self, device):
        return self


class FakeImg:
    size = (100, 100)
    def convert(self, mode):
        return self
    def resize(self, size, *a):
        return self


class FakeTok:
    def apply_chat_template(self, messages, add_generation_prompt=True):
        return "USER: " + messages[0]["content"][1]["text"] + " ASSISTANT:"

    def __call__(self, images=None, text=None, **kw):
        return Inputs(input_ids=np.array([_ids(text)]))

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in VOCAB.items()}
        return " ".join(inv[int(i)] for i in ids)


class FakeModel:
    """Echoes the prompt (like HF generate) and appends a fixed answer."""
    def __init__(self, answer, fail_on=None):
        self.answer, self.fail_on, self.calls = answer, fail_on, 0

    def generate(self, input_ids, **kw):
        self.calls += 1
        if self.fail_on == self.calls:
            raise RuntimeError("CUDA OOM (simulated)")
        return np.array([list(input_ids[0]) + _ids(self.answer)])


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MC_WORK_DIR", str(tmp_path))
    import importlib, config, generate
    importlib.reload(config); importlib.reload(generate)
    monkeypatch.setattr(config, "PROMPT", "Provide your caption between <CAPTION> and </CAPTION> .")
    return generate


def test_old_and_bug_cannot_happen(env):
    subset = [{"image": FakeImg()} for _ in range(3)]
    p = env.run_generation("qwen3vl_8b", "grpo", subset, ["r"] * 3, tags=("<CAPTION>", "</CAPTION>"),
                           model=FakeModel("<CAPTION> axial ct of the chest </CAPTION>"),
                           tokenizer=FakeTok(), device="cpu")
    rows = env.read_jsonl(p)
    assert all(r["generated"] == "axial ct of the chest" for r in rows)   # not "and"
    assert all("Provide" not in r["raw"] for r in rows)                   # prompt not decoded


def test_resume_and_error_rows(env):
    subset = [{"image": FakeImg()} for _ in range(5)]
    tok = FakeTok()
    m1 = FakeModel("mri of the brain", fail_on=2)
    p = env.run_generation("llava15_7b", "zs", subset, ["r"] * 5, limit=3, model=m1, tokenizer=tok, device="cpu")
    rows = env.read_jsonl(p)
    assert [r["sample_id"] for r in rows] == [0, 1, 2]
    assert rows[1]["error"].startswith("RuntimeError") and rows[1]["generated"] == ""
    m2 = FakeModel("mri of the brain")
    env.run_generation("llava15_7b", "zs", subset, ["r"] * 5, model=m2, tokenizer=tok, device="cpu")
    assert m2.calls == 3                                   # failed sample 1 retried + new 3,4
    rows = env.read_jsonl(p)
    assert len(rows) == 5 and not any(r["error"] for r in rows)


def test_fail_fast_when_everything_errors(env):
    class Broken(FakeModel):
        def generate(self, input_ids, **kw):
            self.calls += 1
            raise RuntimeError("Expected all tensors to be on the same device")
    m = Broken("x")
    subset = [{"image": FakeImg()} for _ in range(10)]
    with pytest.raises(RuntimeError, match="first 3 samples all failed"):
        env.run_generation("paligemma3b", "zs", subset, ["r"] * 10, model=m, tokenizer=FakeTok(), device="cpu")
    assert m.calls == 3


def test_paligemma_zs_uses_native_prefix(env):
    import config
    assert env.prompt_for("paligemma3b", "zs") == config.PALIGEMMA_ZS_PREFIX
    assert env.prompt_for("paligemma3b", "ft") == config.PROMPT


def test_legacy_grpo_prompt_and_tag_flag(env):
    import config
    assert env.prompt_for("qwen3vl_8b", "grpo_legacy") == config.LEGACY_GRPO_PROMPT
    subset = [{"image": FakeImg()} for _ in range(2)]
    p = env.run_generation("qwen3vl_8b", "grpo_legacy", subset, ["r"] * 2, tags=config.LEGACY_TAGS,
                           model=FakeModel("no tags here"), tokenizer=FakeTok(), device="cpu")
    rows = env.read_jsonl(p)
    assert all(r["tag_found"] is False and r["generated"] == "no tags here" for r in rows)


def test_resize_matches_unsloth_rule():
    from PIL import Image
    import generate as G
    img = Image.new("RGB", (1000, 500))
    assert G.resize_like_unsloth(img, 512).size == (512, 256)          # width-based, aspect kept
    assert G.resize_like_unsloth(Image.new("RGB", (300, 900)), 512).size == (300, 900)   # width <= size: untouched
    assert G.resize_like_unsloth(Image.new("RGB", (1001, 333)), 336).size == (336, 112)
    assert G.resize_like_unsloth(img, (224, 224)).size == (224, 224)
    assert G.resize_like_unsloth(img, None).size == (1000, 500)


def test_train_image_size_rule():
    import generate as G
    class VC: image_size = 560
    class Cfg: vision_config = VC()
    class M: config = Cfg()
    assert G.train_image_size(M()) == 560
    class VC2: pass
    class Cfg2: vision_config = VC2()
    class M2: config = Cfg2()
    assert G.train_image_size(M2()) == 512                              # Qwen2-VL fallback
