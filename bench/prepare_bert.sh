#!/usr/bin/env bash
# The BERT model data (src/gl/ai/python/bert.py). Argument: base (default) or large; downloads about 2 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-.venv/bert-gl-preprocess/bin/python}" src/gl/ai/python/bert.py "${1:-base}"
