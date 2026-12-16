"""Score model summaries and human reference summaries with AlignScore.

Example:
    python evaluation/run_alignscore.py \
        --run_dir results/bart-large-mle-full-02/step-15000 \
        --ckpt checkpoints/AlignScore-large.ckpt --model roberta-large --device cuda
"""
import argparse
import json
import os

import nltk
from alignscore import AlignScore


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", required=True, help="folder with test_by_id.jsonl")
parser.add_argument("--test_file", default="data/samsum/test.json")
parser.add_argument("--ckpt", required=True, help="AlignScore-base.ckpt or AlignScore-large.ckpt")
parser.add_argument("--model", default="roberta-large", choices=["roberta-base", "roberta-large"])
parser.add_argument("--device", default="cuda")
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--limit", type=int, default=None, help="score only the first N examples")
args = parser.parse_args()

nltk.download("punkt", quiet=True)

preds = read_jsonl(os.path.join(args.run_dir, "test_by_id.jsonl"))[: args.limit]
test = {row["id"]: row for row in read_jsonl(args.test_file)}

contexts = [test[p["id"]]["text"] for p in preds]
model_summaries = [p["prediction"] for p in preds]
human_summaries = [test[p["id"]]["summary"] for p in preds]

scorer = AlignScore(model=args.model, batch_size=args.batch_size, device=args.device,
                    ckpt_path=args.ckpt, evaluation_mode="nli_sp")
model_scores = scorer.score(contexts=contexts, claims=model_summaries)
human_scores = scorer.score(contexts=contexts, claims=human_summaries)

result = {
    "alignscore_model": args.model,
    "n": len(preds),
    "model_mean": sum(model_scores) / len(model_scores),
    "human_reference_mean": sum(human_scores) / len(human_scores),
    "paper": {"model_mle_bart": 0.82, "human_reference": 0.80},
}
size = "large" if "large" in args.model else "base"
out_path = os.path.join(args.run_dir, f"alignscore_{size}.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({**result, "model_scores": model_scores, "human_scores": human_scores}, f, indent=2)

print(json.dumps(result, indent=2))
print("saved to", out_path)
