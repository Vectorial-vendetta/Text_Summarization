# Factual Dialogue Summarization: reproduction of the MLE BART baseline

Deep NLP course project (Politecnico di Torino, 2026/27), topic T2.

We reproduce the **MLE BART-large baseline on SAMSum** from:

> Rongxin Zhu, Jey Han Lau, Jianzhong Qi. *Factual Dialogue Summarization via Learning from Large Language Models.* COLING 2025. [Paper](https://aclanthology.org/2025.coling-main.302) · [Original code](https://github.com/731935354/symbolic_distill_contrastive_summ)

## Team: Vectorial Vendetta

| Member | Student ID |
|---|---|
| Parastoo Tavakoli Basti | s336976 |
| _Name_ | _sXXXXXX_ |
| _Name_ | _sXXXXXX_ |
| _Name_ | _sXXXXXX_ |
| _Name_ | _sXXXXXX_ |

## About this repository

This repository is a fork of the original code, with the fixes we needed to make it run (see [Changes](#changes-from-the-original-code)). The authors' original README is kept in [`README_original.md`](README_original.md).

## Results

MLE BART-large on the SAMSum test set (819 dialogues):

| Metric | Paper (Table 2) | Ours |
|---|---|---|
| ROUGE-1 | 0.52 | **0.517** |
| ROUGE-2 | 0.28 | **0.267** |
| AlignScore-large, model summaries | 0.82 | **0.809** |
| AlignScore-large, human reference summaries | 0.80 | **0.805** |

Every metric is within 0.01 of the paper.

**Which AlignScore?** The paper does not say whether it used AlignScore-base or -large. With AlignScore-base we got 0.743 for our model, and only 0.677 for the *human references* (first 200 test dialogues), far below the paper's 0.80. With AlignScore-large, the human references score 0.805, matching the paper, so the paper most likely used AlignScore-large.

Raw outputs: [`results/bart-large-mle-full-02/step-15000/`](results/bart-large-mle-full-02/step-15000/) (test predictions, `predict_results.json`, `alignscore_large.json`, `run_info.json` with GPU, versions and data hashes).

## Repository layout

| Path | What it is |
|---|---|
| `00_setup.ipynb` | Data preparation, training (smoke test on CPU or full run), ROUGE vs paper |
| `01_evaluation.ipynb` | AlignScore evaluation (run with the `align` environment) |
| `evaluation/run_alignscore.py` | AlignScore for model and human summaries, as a script (used on GPU) |
| `hpc/` | Scripts to run training on the Politecnico HPC cluster (Slurm). See [`hpc/README.md`](hpc/README.md) |
| `results/` | Outputs of our runs |
| `finetuning/`, `margin_contrast/`, `pair_contrast/` | Original training code (with fixes) |

## How to reproduce

### 1. Training environment

Python 3.10 or 3.11 (not 3.12: `tokenizers==0.13.3` has no wheel for it).

```bash
conda create -n t2 -c conda-forge --override-channels python=3.10 -y
conda activate t2
pip install torch==2.1.2   # for GPU, install the CUDA build from pytorch.org
pip install transformers==4.30.2 tokenizers==0.13.3 datasets==2.14.7 accelerate==0.21.0 evaluate==0.4.1 rouge_score nltk sentencepiece "protobuf<4" "numpy<2" py7zr ipykernel
```

### 2. Data and training

Open `00_setup.ipynb` with the `t2` kernel.

- `SMOKE_TEST = True`: bart-base, 10 steps, 50 training dialogues. Runs on a laptop CPU in a few minutes and checks that everything works.
- `SMOKE_TEST = False`: the full run with the paper's settings (bart-large, 15,000 steps, lr 3e-5, batch 2 × gradient accumulation 16 = 32, source/target length 512/128). Needs a GPU with at least 16 GB. We trained on one NVIDIA A40 (the paper reports 4–72 h per run on an A100).

The notebook downloads SAMSum, writes `data/samsum/{train,validation,test}.json`, checks that the test ids match the authors' `data/samsum.test.json`, trains, and prints ROUGE next to the paper's numbers.

On the HPC cluster, use the scripts in `hpc/` instead (`hpc/run.sh submit baseline <run-id>`).

### 3. AlignScore environment (separate)

AlignScore needs `torch<2`, so it gets its own environment.

```bash
conda create -n align -c conda-forge --override-channels python=3.10 -y
conda activate align
pip install torch==1.13.1
git clone https://github.com/yuh-zha/AlignScore
pip install ./AlignScore
pip install "transformers==4.30.2" "tokenizers==0.13.3" "numpy<2" "setuptools<81" ipykernel
python -m spacy download en_core_web_sm
```

Checkpoints: [AlignScore-large.ckpt](https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt) (used for the results above) and [AlignScore-base.ckpt](https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-base.ckpt).

```bash
python evaluation/run_alignscore.py --run_dir results/bart-large-mle-full-02/step-15000 \
    --ckpt checkpoints/AlignScore-large.ckpt --model roberta-large --device cuda
```

## Changes from the original code

| # | Problem | Fix |
|---|---|---|
| 1 | `finetuning/run_summarization.py` line 55 imports `src.finetuning.trainer`, but there is no `src/` folder, so the script crashes. | Import `finetuning.trainer` and set `PYTHONPATH` to the repo root. |
| 2 | `transformers==4.30.2` needs `tokenizers==0.13.3`, which has no wheel for Python 3.12. | Use Python 3.10 or 3.11. |
| 3 | The dataset `Samsung/samsum` is no longer on the Hugging Face Hub. | Use the mirror `knkarthick/samsum`. |
| 4 | The script expects the dialogue column to be named `text`; SAMSum calls it `dialogue`. | Rename it when writing the data files. |
| 5 | The script accepts only `.json` or `.csv` files, not `.jsonl`. | Save JSON Lines with a `.json` extension, as the authors do. |
| 6 | Predictions are written with the system encoding, which crashes on non-ASCII characters (Windows, and on the HPC). | Set `PYTHONUTF8=1`. |
| 7 | The README commands log to Weights & Biases. | Use `--report_to none`. |
| 8 | AlignScore does not pin `transformers`; new versions removed `AdamW` and need torch ≥ 2.1. | Pin `transformers==4.30.2` in the AlignScore environment. |
| 9 | `pytorch_lightning` 1.x (needed by AlignScore) imports `pkg_resources`, which `setuptools` ≥ 81 removed. | Pin `setuptools<81`. |

## Differences from the paper

- The SAMSum mirror has 14,731 training dialogues; the paper reports 14,732. The test set is identical (all 819 ids match the authors' file, in the same order).
- The paper picks the checkpoint with the best AlignScore on the validation set. We report the last checkpoint (step 15,000). This may explain the small gap in AlignScore (0.809 vs 0.82).
- We did not compute G-Eval (it needs the paid OpenAI API).

## Credits

Original code and method: Zhu, Lau and Qi (MIT license, see `LICENSE`). AlignScore: [Zha et al., 2023](https://github.com/yuh-zha/AlignScore).
