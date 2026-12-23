#!/bin/sh
set -eu
cd "${ASR_HOME:-$HOME/asr-server}"
MODELSCOPE_BIN="${MODELSCOPE_BIN:-$HOME/.venvs/asr/bin/modelscope}"
MODEL_ID="${ASR_MODEL_ID:-Qwen/Qwen3-ASR-1.7B}"
MODEL_DIR="${ASR_MODEL_DIR:-$PWD/Qwen3-ASR-1.7B}"
"$MODELSCOPE_BIN" download --model "$MODEL_ID" --local_dir "$MODEL_DIR"
