# Extension: distillation from LLM summaries with a compact backbone in a low-data regime

Extension of the reproduction of *Factual Dialogue Summarization via Learning from Large Language Models* (Zhu, Lau, Qi, COLING 2025).
Folder: `extensions/model_exploration/` — author: **TODO: your name** — branch: **TODO: branch name**.

**Question.** The paper distills ChatGPT summaries into BART-large, PEGASUS-large and Flan-T5-large. Does distillation still improve the factual consistency of a compact model (`facebook/bart-base`) trained on only 160 dialogues, and does the contrastive term (PairContrast) add anything on top of sequence-level distillation (SeqDistill)?

## Results at a glance
BART-base, 160 training dialogues, SAMSum test set (819 dialogues), mean ± std over 3 seeds (42, 43, 44). AlignScore uses the **large** checkpoint (see "Notes").

| Method | AlignScore | Coherence | Fluency | Relevance | ROUGE-1 | ROUGE-2 | Words |
|---|---|---|---|---|---|---|---|
| Human reference | 0.795 | 0.920 | 0.925 | 0.966 | – | – | 20.0 |
| MLE | 0.546 ± 0.019 | 0.870 ± 0.004 | 0.919 ± 0.002 | 0.762 ± 0.002 | 0.432 ± 0.003 | 0.182 ± 0.001 | 15.5 ± 0.1 |
| SeqDistill | 0.657 ± 0.007 | 0.920 ± 0.002 | 0.911 ± 0.003 | 0.811 ± 0.007 | 0.391 ± 0.002 | 0.149 ± 0.003 | 32.5 ± 1.2 |
| PairContrast | 0.671 ± 0.008 | 0.909 ± 0.004 | 0.906 ± 0.003 | 0.796 ± 0.009 | 0.401 ± 0.001 | 0.158 ± 0.002 | 26.8 ± 1.5 |

- Distillation (SeqDistill, PairContrast) improves factual consistency over MLE by about 0.11–0.12 AlignScore; the gain remains when comparing summaries of similar length.
- PairContrast vs SeqDistill: +0.014 AlignScore, but no difference once summary length is controlled (the contrastive term gives no demonstrated benefit in this setting).
- Distilled models write longer summaries and have lower ROUGE, as in the paper. No model reaches the human-reference AlignScore.
- Full analysis and limitations: see the report section (`report/extension_model_exploration.tex`).

## Folder content
```
extensions/model_exploration/
├── README.md
├── notebooks/
│   ├── colab_data_prep.ipynb          # 1. builds all data files
│   ├── colab_run_train.ipynb          # 2a. one training run (used for the seed-42 runs)
│   ├── run_train_multi.ipynb          # 2b. several runs in a row (Colab or Kaggle)
│   ├── colab_run_eval.ipynb           # 3. AlignScore + UniEval + ROUGE, results table
│   ├── colab_analysis.ipynb           # 4. length analysis, paired bootstrap, examples (CPU only)
│   └── smoke_tests/                   # 20-step checks of the pipeline (not results)
├── results/
│   └── results_all_runs.csv           # per-run metrics (copy of the file produced by step 3)
└── report/
    └── extension_model_exploration.tex
```
The original code of the paper (`finetuning/`, `pair_contrast/`, `evaluation/`) is **not modified**: the notebooks apply two one-line import fixes with `sed` after cloning (see "Notes").

## How to reproduce
Everything runs on Google Colab with a GPU (steps 1–3) and a Google Drive account; step 4 needs no GPU.
GPU used: **TODO: model printed at the start of the training notebook**. Measured time of one PairContrast run (400 steps + generation on the 819 test dialogues): about 12 minutes. Times of the MLE and SeqDistill runs were not recorded.

1. **Data** — run `colab_data_prep.ipynb` (no GPU). It reads two files from the original repository (`data/samsum_contrast_200.jsonl`, `data/samsum.test.json`), downloads the SAMSum validation split from Hugging Face (`knkarthick/samsum`) and writes to `MyDrive/nlp_data`: the 160/40 split of the 200 released dialogues (seed 42), the MLE and SeqDistill training files, a 200-dialogue validation sample, and the test set in the formats needed.
2. **Training** — one run with `colab_run_train.ipynb` (set `METHOD` and `SEED`), or several with `run_train_multi.ipynb`. To obtain the nine runs of the report, set in the parameter cell:
   ```python
   RUN_LIST = [dict(method=m, seed=s, steps=400, **BART) for s in (42, 43, 44) for m in ("mle", "seqdistill", "pairs")]
   ```
   (the seed-42 runs were produced with `colab_run_train.ipynb` and seeds 43–44 with an earlier version of the multi-run notebook; the training commands are identical). Outputs go to `MyDrive/nlp_runs/<model>_<method>_s<seed>/` (generated summaries, `params.json` with parameters/commit/duration, `train.log`, checkpoint for the seed-42 runs).
3. **Evaluation** — run `colab_run_eval.ipynb` with `ALIGN = "large"`. It evaluates every run without `metrics.json` and writes `nlp_runs/results_all_runs.csv`. The `_humanref` pseudo-run evaluates the human references as a calibration check: AlignScore should be close to the paper's 0.80 (we obtain 0.795).
4. **Analysis** — run `colab_analysis.ipynb` on a CPU runtime: summary length, paired bootstrap between methods, length-matched comparison, qualitative examples.

### Training protocol (identical for all methods)
| Parameter | Value |
|---|---|
| Model | `facebook/bart-base` |
| Training data | 160 of the 200 dialogues released by the authors (3 ChatGPT positive/negative pairs each); 40 held out as PairContrast dev set |
| Optimizer steps / effective batch size | 400 / 8 (5 epochs for SeqDistill and PairContrast, 20 for MLE) |
| Learning rate / weight decay | 3e-5 / 0.01 |
| Max input / target length | 512 / 128 tokens |
| PairContrast coefficient (`--theta`) | 1.0, no hyperparameter search |
| Checkpoint | final (step 400), no model selection |
| Seeds | 42, 43, 44 |
| Software | Python 3.10, PyTorch 2.1.2, Transformers 4.30.2, Datasets 2.14.7, Accelerate 0.24.1 |

## Notes
- **Python 3.10 environment.** `transformers==4.30.2` (required by the code) does not install on recent Python versions (no pre-built `tokenizers<0.14`), so the notebooks create a Python 3.10 environment with `uv`.
- **Two import fixes**, applied by the notebooks with `sed`: `finetuning/run_summarization.py` imports `src.finetuning.trainer` (should be `finetuning.trainer`) and `pair_contrast/pair_contrast_train.py` imports `ContrastiveTrainer` from the wrong module (it is in `pair_contrast_trainer`).
- **Input formats.** `run_summarization.py` accepts only `.json`/`.csv` files and requires train/validation/test to have the same columns (`text`, `summary`); the notebooks prepare the files accordingly.
- **AlignScore checkpoint.** The evaluation script in the original repository hard-codes `roberta-base`, but with the base checkpoint the human references score 0.69; with the **large** checkpoint (RoBERTa-large) they score 0.795, matching the paper (0.80). All reported numbers use the large checkpoint (`alignscore_variant = large` in every `metrics.json`; older values are kept as `alignscore_base`). The team's baseline reproduction reached the same conclusion.
- **One test dialogue in the training file.** One of the 200 released dialogues also appears in the SAMSum test set (exact match after whitespace normalisation); it was not removed. Overlap with the validation set: **TODO: result of the check, or remove this line**.
- **Reproducibility.** Bitwise reproducibility was not verified; small differences are expected across GPU types and library versions.
- **Kaggle.** `run_train_multi.ipynb` also runs on Kaggle (data from an attached Dataset, results in `/kaggle/working/nlp_runs`); it was **not** tested there.

## Not done
- A MLE control with fewer steps (100 steps = 5 epochs) to check how much of the MLE gap is due to over-fitting: the default `RUN_LIST` of `run_train_multi.ipynb` contains it but it was not run.
- Flan-T5-base: also in the default `RUN_LIST` of `run_train_multi.ipynb` (with the `summarize: ` prefix for MLE/SeqDistill, as PairContrast adds it automatically) but never run, so the code path is untested.
- Domain adaptation (SAMSum → DialogSum): not started.

## Licenses and data
The original code is released under the Apache License 2.0 (`LICENSE` file of the paper's repository; the paper's appendix mentions MIT). SAMSum is distributed under CC BY-NC-ND 4.0, as stated in the paper's appendix. The 200 dialogues with ChatGPT-generated positives/negatives come from the authors' repository.
