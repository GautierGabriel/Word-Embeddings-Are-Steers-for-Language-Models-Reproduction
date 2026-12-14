#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
python experiment.py qwen --mode vector
PYTHONPATH="$PWD/.v5" python experiment.py ministral --mode vector
python score.py
python plot.py