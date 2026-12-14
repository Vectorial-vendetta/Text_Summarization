#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

venv=${HPC_VENV:-$PWD/.venv-hpc}
python_bin=${PYTHON_BIN:-python3.11}
case ${1:-gpu} in
    gpu) torch_args=(--extra-index-url https://download.pytorch.org/whl/cu121 torch==2.2.2+cu121) ;;
    cpu) torch_args=(torch==2.2.2) ;;
    *) echo 'Usage: hpc/setup.sh [gpu|cpu]' >&2; exit 2 ;;
esac

"$python_bin" -m venv "$venv"
"$venv/bin/python" -m pip install "${torch_args[@]}" -r hpc/requirements.txt
mkdir -p "$venv/nltk_data"
export NLTK_DATA="$venv/nltk_data"
export HF_HOME=${HF_HOME:-$PWD/runs/hf-cache}
"$venv/bin/python" -c 'import nltk; nltk.download("punkt", download_dir=nltk.data.path[0], raise_on_error=True)'
"$venv/bin/python" -c 'import evaluate, torch; evaluate.load("rouge"); print("PyTorch", torch.__version__)'
