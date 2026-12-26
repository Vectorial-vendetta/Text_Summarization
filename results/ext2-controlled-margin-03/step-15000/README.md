# Extension 2 Controlled MarginContrast

Legion job `2257377` fine-tuned BART-large for 15,000 optimizer steps using 300 controlled training dialogues and 100 contrastive development dialogues. The final checkpoint was evaluated on 819 SAMSum test dialogues and 818 original validation dialogues.

## Test ROUGE

| ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
| ---: | ---: | ---: | ---: |
| 39.3456 | 13.4361 | 30.0675 | 33.7966 |

- [Generated test summaries by dialogue ID](test_by_id.jsonl)
- [Generated validation summaries by dialogue ID](validation_by_id.jsonl)
- [Final training, validation, and test metrics](training_metrics.json)
- [Run parameters and input checksums](run_info.json)

The run used a padding fix that maps prediction padding from `-100` to the tokenizer padding ID before decoding for ROUGE. The run metadata records the base commit and the working-tree modification.

## Test AlignScore-large

Legion job `2260387` scored the same 819 SAMSum test dialogues with RoBERTa-large in `nli_sp` mode.

| Summaries | Mean AlignScore |
| --- | ---: |
| Controlled MarginContrast | 0.6572 |
| Human reference | 0.8054 |

[Per-dialogue scores and test IDs](alignscore_large.json)
