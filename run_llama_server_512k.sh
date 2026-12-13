#!/usr/bin/env bash
set -euo pipefail
MODEL_GGUF="${MODEL_GGUF:-./Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00001-of-00002.gguf}"
PRELOAD_SO="${PRELOAD_SO:-./libgguf_ple_thp_preload.so}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-262144}"
if [[ -f "./Qwen4-35B-A3B-ngram-Q8_0.gguf" && ! -e "./Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00002-of-00002.gguf" ]]; then ln -sfn "Qwen4-35B-A3B-ngram-Q8_0.gguf" "Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00002-of-00002.gguf"; fi
export GGUF_PLE_MADV_RANDOM=1
export GGUF_THP_MADVISE=1
export MALLOC_ARENA_MAX=2
if [[ -f "$PRELOAD_SO" ]]; then
  export LD_PRELOAD="$PRELOAD_SO"
fi
exec "$LLAMA_SERVER_BIN" \
  -m "$MODEL_GGUF" \
  --ple "${PLE_GGUF:-./Qwen4-35B-A3B-ngram-Q8_0.gguf}" \
  --host 0.0.0.0 --port "$PORT" \
  -ngl 99 --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --cache-ram 512 --cache-idle-slots \
  -c "$CTX_SIZE" --flash-attn on -ctk q8_0 -ctv q4_0 \
  -b 1024 -ub 512 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q8_0 -ctvd q4_0 --ctx-size-draft 16384 \
  --jinja --metrics
