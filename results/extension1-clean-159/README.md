# Extension 1 clean results

BART-base was fine-tuned on a clean subset of 159 SAMSum training dialogues using MLE, SeqDistill, and PairContrast. Each method used seeds 42, 43, and 44, 400 optimizer steps, and an effective batch size of 8. The step-400 outputs cover the same 819 test dialogues in all nine runs.

ROUGE is reported on a 0–100 scale, with stemming and sentence splitting for ROUGE-Lsum. The table gives the mean and sample standard deviation across three seeds.

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
| --- | ---: | ---: | ---: | ---: |
| MLE | 43.16 ± 0.11 | 18.25 ± 0.19 | 35.00 ± 0.23 | 39.02 ± 0.22 |
| SeqDistill | 39.36 ± 0.32 | 15.05 ± 0.17 | 30.63 ± 0.27 | 35.09 ± 0.24 |
| PairContrast | 39.84 ± 0.25 | 15.52 ± 0.22 | 31.50 ± 0.24 | 35.34 ± 0.23 |

- [Per-run ROUGE scores and timings](rouge_test_by_run.csv)
- [ROUGE means and standard deviations](rouge_test_summary.csv)
- Each run directory includes the generated test and validation summaries, their SAMSum IDs, training parameters, and trainer state. The test IDs match the order of the [SAMSum test file](../../data/samsum.test.json). For error analysis, join each run's `test_by_id.jsonl` with the IDs and per-dialogue scores in `alignscore_large.json`.

The clean training dialogues have no exact matches in the test set after whitespace normalization. The 200-dialogue validation set retains three exact dialogue matches with test. The experiment uses fixed step-400 outputs.

## AlignScore-large

Scores were computed with RoBERTa-large in `nli_sp` mode on the same 819 dialogue-summary pairs per run. The table gives the mean and sample standard deviation across three seeds.

| Method | AlignScore |
| --- | ---: |
| MLE | 0.5442 ± 0.0014 |
| SeqDistill | 0.6693 ± 0.0072 |
| PairContrast | 0.6710 ± 0.0111 |

The human-reference mean was 0.7954. PairContrast and SeqDistill both scored higher than MLE, with a difference of about 0.0017 between PairContrast and SeqDistill.

- [Scores by run and seed](alignscore_test_by_run.csv)
- [Means and standard deviations](alignscore_test_summary.csv)
- [Human-reference scores by dialogue](alignscore_human_reference.json)
