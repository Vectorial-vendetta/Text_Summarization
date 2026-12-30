# Extension 2: typed vs generic factual-error negatives

Extension 2 (data enrichment) of *Factual Dialogue Summarization via Learning from Large Language Models* (Zhu, Lau, Qi, COLING 2025).

**Question:** do negatives built from specific error types improve MarginContrast compared with generic factual errors?

**Answer in this setup:** we found no evidence that they do (BART-base, 300 training dialogues, one seed).

## Results

SAMSum test set, 819 dialogues. All models use the same 300 training dialogues.

| Model | AlignScore-large | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Mean words |
|---|---:|---:|---:|---:|---:|---:|
| MLE (control) | 0.578 | 43.02 | 17.31 | 34.47 | 37.91 | 15.5 |
| MarginContrast, typed negatives | 0.603 | 43.11 | 17.87 | 34.74 | 38.18 | 15.2 |
| MarginContrast, generic negatives | 0.609 | 43.20 | 18.42 | 34.80 | 38.42 | 15.0 |

AlignScore differences, with 95% bootstrap intervals over test dialogues (10,000 resamples):

| Comparison | Difference | 95% interval |
|---|---:|---|
| Typed − MLE | +0.025 | [−0.000, +0.049] |
| Generic − MLE | +0.032 | [+0.007, +0.057] |
| Typed − generic | −0.007 | [−0.029, +0.016] |

- Generic negatives improve on MLE. For typed negatives the gain is borderline.
- There is no detectable difference between typed and generic negatives.
- ROUGE is very similar across the three models.
- Human reference summaries score 0.795 on AlignScore-large.

## Data

- **Source:** SAMSum, shuffled with seed 42. Training dialogues come from the train split, contrastive dev dialogues from the validation split.
- **Size:** 300 training dialogues (900 pairs) and 100 dev dialogues (300 pairs).
- **Generator:** `gemini-3.1-flash-lite-preview` (the paper uses ChatGPT).
- **Positives:** 3 summaries per dialogue, shared by the typed and generic sets.
- **Negatives:** one call per positive, each injecting one error.

### Typed negatives

| Category | Meaning | Training pairs |
|---|---|---:|
| Entity | Person, place or object replaced by a contradicted one | 235 |
| Circumstance | Time, place, quantity or manner replaced by a contradicted value | 231 |
| Negation | Meaning reversed | 223 |
| Coreference | Action or statement given to the wrong person | 211 |

The categories are our own definition, not taken from the paper.

Three training dialogues that also appeared in SAMSum validation or test were replaced with new ones. The second part of the training set (beyond the first 200 dialogues) was generated with a second account, using the same model and prompts.

### Generic negatives

Generated with the paper's generic prompt (Figure 2) on the same 900 positives. When the model failed to change a summary, an extra instruction was added to the prompt to force a new error.

Negatives are on average 0.74 words longer than positives in the typed set and 1.01 words longer in the generic set.

### Quality checks (typed set)

- No duplicate dialogues, no negative identical to its positive, no overlap between train, dev and test dialogues.
- About 69 circumstance negatives only add a detail. From a manual reading of about 40 of them, we estimate 15 to 25 weak pairs (2 to 3% of 900).

## Training setup

| Setting | Value |
|---|---|
| Model | `facebook/bart-base` |
| Optimizer steps | 400 |
| Effective batch size | 8 |
| Learning rate / weight decay | 3e-5 / 0.01 |
| Margin θ / weight α | 15 / 1.0 (α = 0 for the MLE control) |
| Max input / output length | 512 / 128 |
| Beam size | 4 |
| Seed | 42 |
| GPU | Tesla T4 (Colab) |

Each model is evaluated at the final step, with no checkpoint selection. All runs use the typed contrastive dev file.

## Files

| Path | Content |
|---|---|
| `DNLP_Project_Extension2.ipynb` | Generation of the typed negatives (train and dev) |
| `DNLP_Extension2_linear.ipynb` | Generation of the generic negatives and data checks |
| `DNLP_Extension2_training_colab.ipynb` | Training, ROUGE, AlignScore, confidence intervals |
| `data/extension2_negatives/` | Typed and generic training sets, typed dev set |
| `results/ext2-typed-vs-generic-s42/` | Outputs of the `typed`, `generic` and `mle300` runs |

## How to reproduce

1. In Google Drive, create `DNLP_Text_Summarization_Project/`.
2. Put the repository zip there as `Text_Summarization-error-analysis.zip`.
3. Copy the files of `data/extension2_negatives/` into `DNLP_Text_Summarization_Project/negatives/`.
4. Open the training notebook in Colab with a T4 GPU and run the cells in order.

The notebook applies a padding fix before training (prediction padding `-100` is mapped to the pad token before decoding). Finished runs found on Drive are skipped.

## Limitations

- BART-base and 400 steps, not the paper's BART-large and 15,000 steps.
- Small training set (300 dialogues) and a single seed. The intervals do not include variation between seeds.
- Only MarginContrast was compared; PairContrast was not run.
- The per-category ablation has not been run.
- Circumstance and entity errors partly overlap.
- Data quality was checked by reading samples, not by full annotation.

