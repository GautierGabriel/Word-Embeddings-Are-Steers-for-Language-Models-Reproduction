#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --target .v5 -r requirements-ministral.txt
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
python prepare_data.py
python experiment.py qwen --mode vector
PYTHONPATH="$PWD/.v5" python experiment.py ministral --mode vector
python score.py
python plot.py
