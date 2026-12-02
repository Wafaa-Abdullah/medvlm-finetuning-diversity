# Output Diversity after Fine-Tuning Medical Vision-Language Models Depends on the Decoder

Code for the paired audit of output diversity in six LoRA-fine-tuned medical vision-language models (VLMs) for radiology figure captioning.

Authors: Wafaa Abdullah, Noha Yehia, Ibrahim Eldesouky Fattoh. Faculty of Computers and Artificial Intelligence, Beni-Suef University.

The manuscript is under review. The citation will be added here on publication.

## What the study does

Each of six open VLMs is fine-tuned with one verified LoRA recipe and compared with its own zero-shot output on the same images:

- **Models:** PaliGemma-3B, Qwen2-VL-7B, Qwen3-VL-8B, Llama-3.2-Vision-11B, LLaVA-1.5-7B and LLaVA-NeXT-7B.
- **Data:** a leakage-checked ROCO split (300 test images) and an external MultiCaRe split (300 images).
- **Decoding:** greedy, beam search and nucleus sampling.
- **Diversity measures:** exact- and near-duplicate rates, distinct-n, Self-BLEU and within-caption repetition.
- **Quality measures:** ROUGE-L, BERTScore (general and biomedical), BioLORD and concept F1.
- **Statistics:** paired permutation tests (diversity) and paired bootstrap (quality), with Holm and Benjamini–Hochberg correction.
- **Caption selection across models:** consensus, image-grounded (BiomedCLIP), and a learned selector (ensemble v2) whose plan is frozen on validation data before a single test on a fresh split.

## Repository layout

| Path | Contents |
|---|---|
| `mc_study/` | Core package: single-source configuration, frozen splits and leakage checks, generation, training recipe and monitor, metrics, statistical tests, ensembles, and figure scripts. |
| `mc_study/config.py` | Every prompt, seed, split rule and hyperparameter. Every output row stores `config_fingerprint()`. |
| `mc_study/tests/` | Unit tests: 44 tests covering metrics, permutation engine, generation, training parts, evaluation and ensembles. |
| `notebooks/` | Kaggle/Colab notebooks for setup, zero-shot generation, fine-tuning, evaluation and regeneration. |
| `kaggle_cells/` | Self-contained Kaggle cells used for the later analyses (see below). Each cell writes the current `mc_study` modules before it runs. |

The notebooks and cells were run on single NVIDIA T4 GPUs on Kaggle and Colab. Some inline comments are in Arabic.

## Mapping to the paper

| Paper part | Files |
|---|---|
| Frozen splits and leakage checks (Methods, Data) | `notebooks/mc_study_01_setup.ipynb`, `mc_study/data.py` |
| Zero-shot generation | `notebooks/mc_study_02_zeroshot.ipynb` |
| Fine-tuning recipe, loss masking and stop-token checks, monitor | `notebooks/mc_study_03_*.ipynb`, `mc_study/train_sft.py`, `mc_study/monitor.py` |
| Additional training seeds | `notebooks/mc_study_03_paligemma_seeds*.ipynb`, `notebooks/mc_study_03b_qwen_seeds.ipynb` |
| PaliGemma native-prefix control | `notebooks/mc_study_03_paligemma_native*.ipynb`, `kaggle_cells/evaluation/paligemma_native_eval_cell.py` |
| Regeneration at training resolution | `notebooks/mc_study_06_*.ipynb` |
| Evaluation, diversity and quality tests | `notebooks/mc_study_04_evaluate.ipynb`, `mc_study/evaluate_runs.py`, `mc_study/metrics.py`, `kaggle_cells/evaluation/` |
| Degenerate baselines and metric blind spots | `kaggle_cells/evaluation/final_cpu_cell.py` |
| Concept F1 (UMLS) | `kaggle_cells/evaluation/concept_f1_cell_v3_py312.py`, `kaggle_cells/evaluation/concept_f1_multicare_py312.py` |
| External test set (MultiCaRe) | `kaggle_cells/multicare/` |
| Decoding ablation and nucleus sample seeds | `kaggle_cells/decoding/` |
| Robustness, modality and reviewer analyses | `kaggle_cells/analyses/` |
| Consensus and image-grounded selection | `notebooks/mc_study_07_ensemble.ipynb`, `mc_study/ensemble.py`, `kaggle_cells/ensemble_v1/` |
| Ensemble v2 (stage A generation, stage B scoring, stage C frozen selection and single test) | `kaggle_cells/ensemble_v2/` |
| Figures | `mc_study/make_fig_*.py` |

## Data, outputs and models

- **ROCO-radiology:** `eltorio/ROCO-radiology` on the Hugging Face Hub.
- **MultiCaRe:** Zenodo record 20416562, version 3.0.1.
- **Study outputs:** frozen split manifests (including the fresh ROCO split for ensemble v2), the saved ensemble v2 plan, all generated captions, per-sample scores and monitor logs: https://huggingface.co/datasets/WafaaFraih/mc-study-v1
- **LoRA adapters:** one Hugging Face model repository per run, `https://huggingface.co/WafaaFraih/mc-{model}-{stage}-s{seed}` (for example `WafaaFraih/mc-llama32v_11b-sftresp-s3407`). Only repositories with the `mc-` prefix belong to this study.

### LoRA adapters (24 repositories)

Stage names: `sftresp` = loss on the response only; `sftfull` = loss on the full sequence with a supervised stop token; `sftnative` = PaliGemma trained and evaluated with its native task prefix; `sft` = first-round run (`mc_study/evaluate_runs.py`, `real_stage`): response-only for PaliGemma, full-sequence for the chat models, and without a supervised stop token for LLaVA-1.5 and LLaVA-NeXT.

- [WafaaFraih/mc-llama32v_11b-sft-s3407](https://huggingface.co/WafaaFraih/mc-llama32v_11b-sft-s3407)
- [WafaaFraih/mc-llama32v_11b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-llama32v_11b-sftresp-s3407)
- [WafaaFraih/mc-llava15_7b-sft-s3407](https://huggingface.co/WafaaFraih/mc-llava15_7b-sft-s3407)
- [WafaaFraih/mc-llava15_7b-sftfull-s3407](https://huggingface.co/WafaaFraih/mc-llava15_7b-sftfull-s3407)
- [WafaaFraih/mc-llava15_7b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-llava15_7b-sftresp-s3407)
- [WafaaFraih/mc-llavanext_7b-sft-s3407](https://huggingface.co/WafaaFraih/mc-llavanext_7b-sft-s3407)
- [WafaaFraih/mc-llavanext_7b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-llavanext_7b-sftresp-s3407)
- [WafaaFraih/mc-paligemma3b-sft-s3407](https://huggingface.co/WafaaFraih/mc-paligemma3b-sft-s3407)
- [WafaaFraih/mc-paligemma3b-sftfull-s1234](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftfull-s1234)
- [WafaaFraih/mc-paligemma3b-sftfull-s3407](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftfull-s3407)
- [WafaaFraih/mc-paligemma3b-sftfull-s42](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftfull-s42)
- [WafaaFraih/mc-paligemma3b-sftnative-s1234](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftnative-s1234)
- [WafaaFraih/mc-paligemma3b-sftnative-s3407](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftnative-s3407)
- [WafaaFraih/mc-paligemma3b-sftnative-s42](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftnative-s42)
- [WafaaFraih/mc-paligemma3b-sftresp-s1234](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftresp-s1234)
- [WafaaFraih/mc-paligemma3b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftresp-s3407)
- [WafaaFraih/mc-paligemma3b-sftresp-s42](https://huggingface.co/WafaaFraih/mc-paligemma3b-sftresp-s42)
- [WafaaFraih/mc-qwen2vl_7b-sft-s3407](https://huggingface.co/WafaaFraih/mc-qwen2vl_7b-sft-s3407)
- [WafaaFraih/mc-qwen2vl_7b-sftresp-s1234](https://huggingface.co/WafaaFraih/mc-qwen2vl_7b-sftresp-s1234)
- [WafaaFraih/mc-qwen2vl_7b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-qwen2vl_7b-sftresp-s3407)
- [WafaaFraih/mc-qwen2vl_7b-sftresp-s42](https://huggingface.co/WafaaFraih/mc-qwen2vl_7b-sftresp-s42)
- [WafaaFraih/mc-qwen3vl_8b-sftresp-s1234](https://huggingface.co/WafaaFraih/mc-qwen3vl_8b-sftresp-s1234)
- [WafaaFraih/mc-qwen3vl_8b-sftresp-s3407](https://huggingface.co/WafaaFraih/mc-qwen3vl_8b-sftresp-s3407)
- [WafaaFraih/mc-qwen3vl_8b-sftresp-s42](https://huggingface.co/WafaaFraih/mc-qwen3vl_8b-sftresp-s42)

## Running

1. Use a T4 GPU session on Kaggle or Colab with internet access.
2. Add a Hugging Face token as the secret `HF_TOKEN`. Tokens are never written in the code.
3. Run the notebooks in numeric order, or a cell from `kaggle_cells/`. Each cell installs its pinned environment in its first part and asks for a session restart.
4. To read or write the results dataset elsewhere, set `MC_HF_RESULTS_REPO`.

Software versions are recorded in every output row and in the paper's Supplementary Section S1.1. The main ones are Unsloth 2026.9–2026.10 and Transformers 5.5.0 or 5.16.1.

Greedy decoding with 4-bit weights and fp16 is not bit-identical across sessions. In one repeated run, 16 of 300 captions differed, and the diversity measures moved by at most one point.

One identifier of an adapter from an earlier, unrelated experiment has been replaced by a placeholder in the code; that adapter is not used in any result reported in the paper.

## Tests

```bash
pip install -r requirements.txt
cd mc_study && python -m pytest -q tests/
```

## Rules the code follows

1. No script defines its own prompt, seed, split or hyperparameter; all come from `config.py`.
2. Generations are saved raw; every metric is recomputed from them.
3. Nothing is tuned on a test split. Selection rules are fixed on validation images, saved, and then applied once.
4. Set-level diversity differences are tested with paired permutation at the full set size. Bootstrap resampling with replacement would create duplicates by itself.

## License

MIT (see `LICENSE`).
