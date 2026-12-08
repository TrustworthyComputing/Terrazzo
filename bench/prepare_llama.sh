#!/usr/bin/env bash
# The Llama model data (src/gl/ai/python/llama.py): weights (16 GB), calibration, test batch.
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-.venv/bert-gl-preprocess/bin/python}" src/gl/ai/python/llama.py
