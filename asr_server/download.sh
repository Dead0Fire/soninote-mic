#!/bin/sh
# Resume Qwen3-ASR-1.7B download via local proxy.
cd "$HOME/asr-server" || exit 1
"$HOME/.venvs/asr/bin/modelscope" download --model Qwen/Qwen3-ASR-1.7B \
  --local_dir "$HOME/asr-server/Qwen3-ASR-1.7B" > "$HOME/asr-server/download3.log" 2>&1 \
  && echo DONE > "$HOME/asr-server/setup.done"
