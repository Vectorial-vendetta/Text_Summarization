# Extension 2: Fine-Grained Factual Error Generation

Dataset and notes for **Extension 2 (Data Enrichment)** of the project based on
*Factual Dialogue Summarization via Learning from Large Language Models* (Zhu, Lau, Qi, COLING 2025).

The paper builds contrastive training data by asking ChatGPT for generic factual errors in a summary.
Here the negative summaries are generated **by error type**, to test whether typed errors improve
MarginContrast / PairContrast training of BART-large on SAMSum.

## Files

| File | Content |
| --- | --- |
| `train_finegrained_contrast_300.jsonl` | **Training file.** 300 SAMSum train dialogues, 3 pos/neg pairs each (900 pairs). Use as `--contrastive_train_file`. |
| `validation_finegrained_contrast.jsonl` | **Dev file.** 100 SAMSum validation dialogues, 3 pairs each (300 pairs). Use as `--contrastive_dev_file`. |
| `train_finegrained_raw_300.jsonl` | Same 300 dialogues with the **error category** of every pair (for the per-category ablation). |
| `validation_finegrained_raw.jsonl` | Same for the dev file. |
| `DNLP_Project_Extension2.ipynb` | Colab notebook used to generate the data. |

### Format

The contrast files use the same format as `data/samsum_contrast_200.jsonl` of the original repo, one JSON object per line:

```json
{
  "dialogue": "...",
  "reference_summary": "...",
  "summaries": [
    {"pos": "factually consistent summary", "neg": "same summary with one error", "factual_errors_of_neg": "where and why"},
    {"pos": "...", "neg": "...", "factual_errors_of_neg": "..."},
    {"pos": "...", "neg": "...", "factual_errors_of_neg": "..."}
  ]
}
```

The raw files keep the same content plus `idx` (position in the SAMSum split) and `category` for each pair
(`pairs[i].category`).

## Error categories

The four categories are defined by us (they are not taken from the paper). Each dialogue gets 3 pairs and the
category rotates as `(idx + i) mod 4`.

| Category | Error injected in the positive summary |
| --- | --- |
| `entity` | A person, place or object replaced by one that the dialogue contradicts |
| `negation` | The meaning of one statement is reversed |
| `circumstance` | A time, place, quantity or manner replaced by a value the dialogue contradicts |
| `coreference` | An action or statement attributed to the wrong person |

Pairs per category in the training file: entity 235, circumstance 231, negation 224, coreference 210.
Dev file: negation 81, circumstance 78, entity 73, coreference 68.

## How the data was generated

- Dialogues: SAMSum (`knkarthick/samsum`), shuffled with `SEED=42`. Train positions 0-301, validation positions 0-100.
- Model: `gemini-3.1-flash-lite-preview` for the whole dataset (free tier).
- For each dialogue: one call for 3 positive summaries, then one call per positive to inject exactly one error of the assigned category.
- Pairs whose negative was identical to the positive are rejected (one dialogue was removed for this reason).

## Quality checks

- Script checks: no duplicate dialogues or positives, no overlap between train and dev, no pair with `neg == pos`.
- Manual reading of samples (not a full annotation): about 2-3% of the pairs are weak, mostly `circumstance` negatives that add a detail the dialogue does not contradict. This is an estimate, not an exact count.

## Limitations

- The generator is Gemini, not ChatGPT as in the paper (free quota). The generic-negatives control uses the same model so that the comparison is fair.
- `circumstance` and `entity` overlap in about 10 cases (e.g. a city or brand replaced by another).
- 300 training dialogues is a small set and one seed was used.

## Usage

Pass the files to the contrastive training scripts of the repo (`margin_contrast/margin_contrast_train.py`,
`pair_contrast/pair_contrast_train.py`):

```
--contrastive_train_file data/extension2/train_finegrained_contrast_300.jsonl
--contrastive_dev_file   data/extension2/validation_finegrained_contrast.jsonl
```

## Control experiment (to be added)

The same 300 dialogues and the same positives with **generic** negatives (the paper's Figure 2 prompt, same model)
will be added in this folder as `train_generic_contrast.jsonl`, so that the only difference between the two
datasets is how the negative is made.
