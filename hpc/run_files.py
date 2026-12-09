import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path


SPLITS = ("train", "validation", "test")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(data_dir, revision):
    from datasets import load_dataset

    dataset = load_dataset("knkarthick/samsum", revision=revision)
    files = {
        split: [
            {"id": row["id"], "text": row["dialogue"], "summary": row["summary"]}
            for row in dataset[split]
            if row["dialogue"] and row["summary"]
        ]
        for split in SPLITS
    }
    original_ids = [str(row["id"]) for row in read_jsonl(Path("data/samsum.test.json"))]
    test_ids = [str(row["id"]) for row in files["test"]]
    if test_ids != original_ids:
        raise ValueError("Prepared test IDs or their order differ from data/samsum.test.json")
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in files.items():
        write_jsonl(data_dir / f"{split}.json", rows)
        print(f"{split}: {len(rows)} rows")


def smoke_inputs(target, data_dir, mode):
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = read_jsonl(data_dir / f"{split}.json")
        write_jsonl(target / f"{split}.json", rows[:50 if split == "train" else 10])
    if mode == "margin-smoke":
        sample = read_jsonl(Path("data/samsum_contrast_200.jsonl"))
        seen = set()
        unique = []
        for row in sample:
            dialogue = row["dialogue"]
            if dialogue not in seen:
                seen.add(dialogue)
                unique.append(row)
        if len(unique) < 20:
            raise ValueError("Need 20 distinct dialogues for the MarginContrast smoke test")
        write_jsonl(target / "contrast_train.jsonl", unique[:16])
        write_jsonl(target / "contrast_dev.jsonl", unique[16:20])


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate(path, contrastive):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"Empty input file: {path}")
    fields = ("dialogue", "reference_summary") if contrastive else ("id", "text", "summary")
    for i, row in enumerate(rows, 1):
        if any(not str(row.get(field) or "").strip() for field in fields):
            raise ValueError(f"{path}:{i} requires {', '.join(fields)}")
        if contrastive:
            pairs = row.get("summaries")
            if not isinstance(pairs, list) or not pairs or any(
                not isinstance(pair, dict)
                or not all(isinstance(pair.get(key), str) and pair[key].strip() for key in ("pos", "neg"))
                for pair in pairs
            ):
                raise ValueError(f"{path}:{i} requires nonempty pos/neg summary pairs")
    return rows


def record(run_dir, mode, model, seed, steps, interval, paths):
    import torch
    import transformers

    contrastive = mode.startswith("margin")
    inputs = {}
    grouped = {}
    names = ("train", "validation", "test", "contrast_dev")
    if not contrastive:
        names = names[:3]
    for name, path in zip(names, paths, strict=True):
        rows = validate(path, contrastive and name in ("train", "contrast_dev"))
        grouped[name] = rows
        inputs[name] = {"name": path.name, "sha256": digest(path), "rows": len(rows)}
    if contrastive:
        train_dialogues = {row["dialogue"] for row in grouped["train"]}
        if any(row["dialogue"] in train_dialogues for row in grouped["contrast_dev"]):
            raise ValueError("Contrastive train and dev contain overlapping dialogues")
    for split in ("validation", "test"):
        if len({str(row["id"]) for row in grouped[split]}) != len(grouped[split]):
            raise ValueError(f"Duplicate IDs in {split}")
    overlap = {str(row["id"]) for row in grouped["validation"]} & {str(row["id"]) for row in grouped["test"]}
    if overlap:
        raise ValueError("Validation and test contain overlapping IDs")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tracked_changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
    run_info = {
        "mode": mode, "run_id": run_dir.name, "model": model, "seed": seed,
        "steps": steps, "eval_every": interval, "code_commit": commit, "tracked_changes": bool(tracked_changes),
        "python": platform.python_version(), "pytorch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and os.getenv("HPC_CPU") != "1" else "CPU",
        "fp16": os.getenv("FP16") == "1", "inputs": inputs,
    }
    if contrastive:
        run_info["theta"] = float(os.getenv("THETA", "15"))
        run_info["alpha"] = float(os.getenv("ALPHA", "1.0"))
    write_json(run_dir / "run_info.json", run_info)
    write_json(run_dir / "input_paths.json", dict(zip(inputs, map(str, paths))))


def verify_inputs(run_dir, paths=None):
    info = json.loads((run_dir / "run_info.json").read_text())
    saved_paths = json.loads((run_dir / "input_paths.json").read_text())
    for i, (name, path) in enumerate(saved_paths.items()):
        current = paths[i] if paths is not None else Path(path)
        if info["inputs"][name]["sha256"] != digest(current):
            raise ValueError(f"Input changed since the run: {current}")
    return info, saved_paths


def collect(run_id, step):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or step < 1:
        raise ValueError("Invalid run ID or step")
    run_dir = Path("runs") / run_id
    if not (run_dir / "completed").is_file():
        raise ValueError(f"Run {run_id} has no successful completion marker")
    info, paths = verify_inputs(run_dir)
    model_dir = run_dir / "model"
    contrastive = info["mode"].startswith("margin")
    split_suffix = {"validation": "oridev_generated_summaries" if contrastive else "generated_summaries",
                    "test": "test_generated_summaries"}
    result = Path("results") / run_id / f"step-{step}"
    result.parent.mkdir(parents=True, exist_ok=True)
    if result.exists():
        raise FileExistsError(f"Already exported: {result}")
    with tempfile.TemporaryDirectory(dir=result.parent) as temp:
        staging = Path(temp)
        for split, suffix in split_suffix.items():
            predictions = json.loads((model_dir / f"STEP-{step}_{suffix}.json").read_text())
            records = read_jsonl(Path(paths[split]))
            if len(predictions) != len(records) or not all(isinstance(item, str) for item in predictions):
                raise ValueError(f"Predictions do not match {split} records")
            write_json(staging / f"{split}_predictions.json", predictions)
            write_jsonl(staging / f"{split}_by_id.jsonl", (
                {"id": row["id"], "prediction": prediction}
                for row, prediction in zip(records, predictions, strict=True)
            ))
        state = model_dir / "trainer_state.json"
        if state.is_file():
            logs = json.loads(state.read_text()).get("log_history", [])
            write_json(staging / "training_metrics.json", [row for row in logs if row.get("step") == step])
        if not contrastive and step == info["steps"]:
            metrics = model_dir / "predict_results.json"
            if metrics.is_file():
                write_json(staging / "predict_results.json", json.loads(metrics.read_text()))
        info["checkpoint_step"] = step
        info["job_ids"] = (run_dir / "job_ids.txt").read_text().splitlines()
        info["checkpoint_retained"] = (model_dir / f"checkpoint-{step}").is_dir()
        write_json(staging / "run_info.json", info)
        staging.rename(result)
    print(result)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--data-dir", type=Path, default=Path("data/samsum"))
    preparation.add_argument("--revision", default="main")
    smoke = commands.add_parser("smoke-inputs")
    smoke.add_argument("target", type=Path)
    smoke.add_argument("data_dir", type=Path)
    smoke.add_argument("mode")
    manifest = commands.add_parser("record")
    manifest.add_argument("run_dir", type=Path)
    manifest.add_argument("mode")
    manifest.add_argument("model")
    for name in ("seed", "steps", "interval"):
        manifest.add_argument(name, type=int)
    manifest.add_argument("paths", type=Path, nargs="+")
    verification = commands.add_parser("verify-inputs")
    verification.add_argument("run_dir", type=Path)
    verification.add_argument("paths", type=Path, nargs="+")
    collection = commands.add_parser("collect")
    collection.add_argument("run_id")
    collection.add_argument("step", type=int)
    args = vars(parser.parse_args())
    action = args.pop("action").replace("-", "_")
    actions = {"prepare": prepare, "smoke_inputs": smoke_inputs, "record": record,
               "verify_inputs": verify_inputs, "collect": collect}
    try:
        actions[action](**args)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
