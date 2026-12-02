"""
Diversity monitor attached to the trainer.

Every `every` optimizer steps (and once at step 0, before any update) it
generates captions for the fixed 30-image monitor subset and logs:
exact collapse, near-duplicate rate, distinct-2, top caption share, the latest
training loss, and ALL captions (so the dominant template can be inspected).

Default is LOG-ONLY: we want the full collapse curve. Pass stop_threshold to
turn it into the early-stopping arm.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable

import metrics as M

try:
    from transformers import TrainerCallback
except ImportError:          # unit tests run without transformers
    TrainerCallback = object


class DiversityMonitor(TrainerCallback):
    def __init__(self, generate_fn: Callable[[], list[str]], every: int, log_path: str,
                 stop_threshold: float | None = None, near_thr: float = 0.7,
                 on_record: Callable[[dict], None] | None = None):
        self.generate_fn, self.every, self.log_path = generate_fn, every, log_path
        self.stop_threshold, self.near_thr, self.on_record = stop_threshold, near_thr, on_record
        self.records: list[dict] = []
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def _logged_steps(self) -> set[int]:
        if not os.path.exists(self.log_path):
            return set()
        with open(self.log_path) as f:
            return {json.loads(l)["step"] for l in f if l.strip()}

    def measure(self, step: int, log_history: list[dict] | None = None) -> dict:
        t0 = time.time()
        caps = self.generate_fn()
        losses = [h["loss"] for h in (log_history or []) if "loss" in h]
        div = M.diversity_report(caps, self.near_thr)
        rec = {
            "step": step,
            "exact_collapse_rate": div["exact_collapse_rate"],
            "exact_duplicate_share": div["exact_duplicate_share"],
            "near_duplicate_rate": div["near_duplicate_rate"],
            "distinct_2": div["distinct_2"],
            "top_caption_share": div["top_caption_share"],
            "top_caption": div["top_caption"],
            "n_empty": div["n_empty"],
            "train_loss": losses[-1] if losses else None,
            "seconds": round(time.time() - t0, 1),
            "stopped": False,
            "captions": caps,
        }
        return rec

    def _record(self, rec: dict, control=None):
        if self.stop_threshold is not None and rec["exact_collapse_rate"] >= self.stop_threshold:
            rec["stopped"] = True
            if control is not None:
                control.should_training_stop = True
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        print(f"  [monitor step {rec['step']}] exact={rec['exact_collapse_rate']:.3f} "
              f"near={rec['near_duplicate_rate']:.3f} d2={rec['distinct_2']:.3f} "
              f"loss={rec['train_loss']} top={rec['top_caption'][:60]!r}"
              + ("  ⛔ STOP" if rec["stopped"] else ""))
        if self.on_record:
            self.on_record(rec)

    # ── Trainer hooks ──
    def on_train_begin(self, args, state, control, **kw):
        if 0 not in self._logged_steps() and state.global_step == 0:
            self._record(self.measure(0), control)

    def on_step_end(self, args, state, control, **kw):
        s = state.global_step
        if s > 0 and s % self.every == 0 and s not in self._logged_steps():
            self._record(self.measure(s, state.log_history), control)

    def on_train_end(self, args, state, control, **kw):
        s = state.global_step
        if s not in self._logged_steps():
            self._record(self.measure(s, state.log_history), control)
