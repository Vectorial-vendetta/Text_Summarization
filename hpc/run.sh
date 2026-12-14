#!/usr/bin/env bash
set -euo pipefail
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
else
    cd "$(dirname "$0")/.."
fi

usage() {
    echo 'Usage: hpc/run.sh prepare | cache MODEL | submit MODE RUN_ID [CONTRAST_TRAIN CONTRAST_DEV] | run MODE RUN_ID [CONTRAST_TRAIN CONTRAST_DEV] | collect RUN_ID STEP' >&2
    echo 'Modes: baseline-smoke, baseline, margin-smoke, margin' >&2
    exit 2
}

venv=${HPC_VENV:-$PWD/.venv-hpc}
python_bin=${HPC_PYTHON:-$venv/bin/python}
export NLTK_DATA=${NLTK_DATA:-$venv/nltk_data}
export HF_HOME=${HF_HOME:-$PWD/runs/hf-cache}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
[[ ${HF_HUB_OFFLINE:-0} != 1 ]] || export TRANSFORMERS_OFFLINE=1

case ${1:-} in
    prepare)
        shift
        exec "$python_bin" hpc/run_files.py prepare "$@" ;;
    cache)
        [[ $# == 2 ]] || usage
        exec "$python_bin" -c 'from huggingface_hub import snapshot_download; import sys; print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "pytorch_model.bin", "model.safetensors", "merges.txt"]))' "$2" ;;
    collect)
        [[ $# == 3 ]] || usage
        exec "$python_bin" hpc/run_files.py collect "$2" "$3" ;;
    submit|run) ;;
    *) usage ;;
esac

(( $# >= 3 )) || usage
action=$1
mode=$2
run_id=$3
shift 3
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || usage
case $mode in
    baseline-smoke|margin-smoke) minutes=00:45:00; (( $# == 0 )) || usage ;;
    baseline) minutes=24:00:00; (( $# == 0 )) || usage ;;
    margin) minutes=24:00:00; (( $# == 2 )) || usage ;;
    *) usage ;;
esac

if [[ "$action" == submit ]]; then
    : "${PARTITION:?Set PARTITION to the GPU partition available to your Slurm account}"
    mkdir -p runs
    sbatch_options=(--parsable --partition "$PARTITION" --gres gpu:1 --nodes 1 --ntasks 1
        --cpus-per-task 4 --mem "${SLURM_MEMORY:-32G}" --time "${WALLTIME:-$minutes}"
        --job-name "$run_id" --output "$PWD/runs/%x-%j.log")
    [[ -z ${SLURM_ACCOUNT:-} ]] || sbatch_options+=(--account "$SLURM_ACCOUNT")
    [[ -z ${SLURM_QOS:-} ]] || sbatch_options+=(--qos "$SLURM_QOS")
    exec sbatch "${sbatch_options[@]}" "$PWD/hpc/run.sh" run "$mode" "$run_id" "$@"
fi

run_dir="$PWD/runs/$run_id"
output_dir="$run_dir/model"
seed=${SEED:-42}
steps=15000
interval=500
input_length=512
target_length=128
beams=4
workers=4
train_file="${SAMSUM_DIR:-$PWD/data/samsum}/train.json"
val_file="${SAMSUM_DIR:-$PWD/data/samsum}/validation.json"
test_file="${SAMSUM_DIR:-$PWD/data/samsum}/test.json"
model=${MODEL:-facebook/bart-large}
if [[ "$mode" == *-smoke ]]; then
    steps=${SMOKE_STEPS:-10}
    interval=$steps
    input_length=128
    target_length=32
    beams=1
    workers=1
    model=${MODEL:-facebook/bart-base}
fi
if [[ ${HPC_CPU:-0} != 1 ]]; then
    "$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable; submit a GPU job with hpc/run.sh submit"; print(torch.cuda.get_device_name(0))'
fi

if [[ ${RESUME:-0} != 1 ]]; then
    mkdir -p runs
    mkdir "$run_dir"
fi
if [[ "$mode" == *-smoke ]]; then
    "$python_bin" hpc/run_files.py smoke-inputs "$run_dir/inputs" "$(dirname "$train_file")" "$mode"
    train_file="$run_dir/inputs/train.json"
    val_file="$run_dir/inputs/validation.json"
    test_file="$run_dir/inputs/test.json"
fi

common=(--model_name_or_path "$model" --output_dir "$output_dir" --validation_file "$val_file"
    --test_file "$test_file" --seed "$seed" --data_seed "$seed"
    --max_target_length "$target_length" --generation_max_length "$target_length" --generation_num_beams "$beams"
    --per_device_eval_batch_size 2 --max_steps "$steps" --do_train --do_eval --do_predict --predict_with_generate
    --learning_rate 3e-5 --evaluation_strategy steps --save_strategy steps --save_steps "$interval"
    --eval_steps "$interval" --save_total_limit 2 --logging_steps 10 --report_to none)
[[ ${HPC_CPU:-0} != 1 ]] || common+=(--no_cuda)
[[ ${FP16:-0} != 1 ]] || common+=(--fp16)

if [[ "$mode" == baseline* ]]; then
    [[ "$mode" != baseline ]] || common+=(--gradient_accumulation_steps 16)
    command=("$python_bin" finetuning/run_summarization.py "${common[@]}" --train_file "$train_file"
        --per_device_train_batch_size 2 --max_source_length "$input_length" --text_column text --summary_column summary)
    datasets=("$train_file" "$val_file" "$test_file")
else
    if [[ "$mode" == margin-smoke ]]; then
        set -- "$run_dir/inputs/contrast_train.jsonl" "$run_dir/inputs/contrast_dev.jsonl"
    else
        common+=(--gradient_accumulation_steps 32)
    fi
    command=("$python_bin" margin_contrast/margin_contrast_train.py "${common[@]}" --data_dir "$PWD"
        --contrastive_train_file "$1" --contrastive_dev_file "$2" --model_type bart --weight_decay 0.01
        --per_device_train_batch_size 1 --ori_dev_test_batch_size 4 --max_input_length "$input_length"
        --preprocessing_num_workers "$workers" --theta "${THETA:-15}" --alpha "${ALPHA:-1.0}")
    datasets=("$1" "$val_file" "$test_file" "$2")
fi

printf -v command_text '%q ' "${command[@]}"
if [[ ${RESUME:-0} == 1 ]]; then
    [[ ! -e "$run_dir/completed" ]] || { echo 'Run already completed' >&2; exit 1; }
    [[ "$command_text" == "$(cat "$run_dir/command.txt")" ]] || { echo 'Resume requires the original training arguments' >&2; exit 1; }
    "$python_bin" hpc/run_files.py verify-inputs "$run_dir" "${datasets[@]}"
    checkpoint=$("$python_bin" -c 'from transformers.trainer_utils import get_last_checkpoint; import sys; path = get_last_checkpoint(sys.argv[1]); sys.exit("No checkpoint available") if path is None else print(path)' "$output_dir")
    command+=(--resume_from_checkpoint "$checkpoint")
else
    printf '%s\n' "$command_text" > "$run_dir/command.txt"
    "$python_bin" hpc/run_files.py record "$run_dir" "$mode" "$model" "$seed" "$steps" "$interval" "${datasets[@]}"
fi
printf '%s\n' "${SLURM_JOB_ID:-local}" >> "$run_dir/job_ids.txt"
printf '%q ' "${command[@]}"
printf '\n'
"${command[@]}" 2>&1 | tee -a "$run_dir/train.log"
touch "$run_dir/completed"
if [[ "$mode" == *-smoke ]]; then
    "$python_bin" hpc/run_files.py collect "$run_id" "$steps"
fi
