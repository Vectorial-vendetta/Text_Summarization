# Error analysis

Md Sayed Hasan, team Vectorial Vendetta

AlignScore gives one number per summary, but it does not say what went wrong. I wanted to know which mistakes our models make, and whether the two extensions reduce them. I took 50 random dialogues from the SAMSum test set and looked at the summaries of five models for each one, so 250 summaries in total.

## Results

| Model | Training dialogues | Summaries with a factual error |
| --- | --- | --- |
| MLE, BART-large (baseline) | 14,731 | 21 of 50 (42%) |
| MarginContrast, BART-large (Extension 2) | 300 | 43 of 50 (86%) |
| MLE, BART-base (Extension 1) | 159 | 40 of 50 (80%) |
| SeqDistill, BART-base (Extension 1) | 159 | 36 of 50 (72%) |
| PairContrast, BART-base (Extension 1) | 159 | 35 of 50 (70%) |

![Error types per model](error_types.png)

The most common mistake overall is mixing up who did what (coreference, 100 of 250 summaries). For example, in dialogue 13813401 the client liked Piper's work, but the baseline wrote "Client liked Bryan's work." AlignScore still gave that summary 0.98.

### Extension 1

SeqDistill and PairContrast have a few wrong summaries less than MLE, but with 50 dialogues the difference is too small to be sure (p = 0.34 and p = 0.23). Mistakes about who did what did not go down: 27 for both, against 20 for MLE.

### Extension 2

The model was trained on four kinds of errors: entity, negation, circumstance and coreference. I expected fewer of these, but that did not happen in this run. Coreference errors went up from 8 to 18 compared with the baseline. Invented content went from 1 to 13 and wrong actions from 6 to 18, and the model was not trained on those two.

I also found 9 test summaries, out of all 819, that end in a long list of repeated names. Dialogue 13813083 is a clear one.

I think the main reason is overfitting. The run did 400 epochs on 300 dialogues, and the loss is 0.059 on the training data but 23.1 on the contrastive development data. The baseline also saw far more dialogues, so this comparison cannot tell us if the method itself is weak. The training data looks fine: none of the 300 dialogues is in the test set.

Two things could help:

1. Choose the checkpoint on the validation set. We have predictions for every 500 steps, so no new training is needed.
2. Train MLE on the same 300 dialogues, so that both models see the same amount of data.

### AlignScore

A low AlignScore is a good warning: 67 of the 68 summaries at or below 0.5 had an error. A high score is less safe, because 25 of the 72 summaries above 0.95 were also wrong.

## How I did it

1. The first labels came from an AI assistant (Claude), with the model names hidden.
2. I checked 50 random summaries without seeing those labels. I was unsure about one. For the other 49, my answer was the same in 44 cases (Cohen's kappa 0.70).
3. I made the final decision on 12 summaries where a second list of labels was different, and wrote down my reasons. This changed 11 labels.
4. I went through 40 more summaries and wrote a reason for each error. These came from dialogues without disputed labels, so I did not use them for the agreement score.

In total I judged 101 of the 250 summaries. The other 149 only have the AI label. I also used Claude for the script and for help with writing this page.

## Limits

- 50 dialogues is a small sample.
- I mostly checked if a summary is wrong, not which type of error it has, so the type counts are less certain.
- For Extension 1 I only used the outputs of seed 42.

## Files

- `error_annotations.csv`: every summary with its labels, my decisions and my reasons
- `error_analysis.py`: makes the counts, the table and the figure
- `error_types.pdf`, `error_types.png`, `error_types.tex`, `error_types.csv`: figure and table for the report

To run it again from the main folder:

```
pip install pandas scipy matplotlib
python error_analysis/error_analysis.py
```
