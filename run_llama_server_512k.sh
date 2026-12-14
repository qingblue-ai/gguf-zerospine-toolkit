#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
if [[ -f "./Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00001-of-00002.gguf" ]]; then
  DEFAULT_MODEL="./Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00001-of-00002.gguf"
  EXPECTED_SHARD2="./Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00002-of-00002.gguf"
elif [[ -f "./Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00001-of-00002.gguf" ]]; then
  DEFAULT_MODEL="./Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00001-of-00002.gguf"
  EXPECTED_SHARD2="./Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00002-of-00002.gguf"
else
  DEFAULT_MODEL="./Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00001-of-00002.gguf"
  EXPECTED_SHARD2="./Qwen4-35B-A3B-ZeroSpine-512K-IQ3_S-00002-of-00002.gguf"
fi
MODEL_GGUF="${MODEL_GGUF:-$DEFAULT_MODEL}"
PLE_GGUF="${PLE_GGUF:-./Qwen4-35B-A3B-ngram-Q8_0.gguf}"
PRELOAD_SO="${PRELOAD_SO:-./libgguf_ple_thp_preload.so}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-524288}"
if [[ -f "$PLE_GGUF" && ! -e "$EXPECTED_SHARD2" ]]; then
  ln -sfn "$(basename "$PLE_GGUF")" "$EXPECTED_SHARD2"
fi
if [[ ! -f "$PRELOAD_SO" && -f "./gguf_ple_thp_preload.c" ]] && command -v cc >/dev/null 2>&1; then
  cc -O3 -shared -fPIC ./gguf_ple_thp_preload.c -o ./libgguf_ple_thp_preload.so -ldl -lpthread
  chmod 0755 ./libgguf_ple_thp_preload.so
fi
export GGUF_PLE_MADV_RANDOM=1
export GGUF_THP_MADVISE=1
export MALLOC_ARENA_MAX=2
if [[ -n "${PRELOAD_SO:-}" && -f "$PRELOAD_SO" ]]; then
  if [[ -L "$PRELOAD_SO" || ! -O "$PRELOAD_SO" ]]; then
    echo "ERROR: PRELOAD_SO must be a regular non-symlink owned by effective UID" >&2
    exit 1
  fi
  _preload_perm="$(stat -c '%a' "$PRELOAD_SO" 2>/dev/null || stat -f '%Lp' "$PRELOAD_SO")"
  if (( (8#$_preload_perm & 8#022) != 0 )); then
    echo "ERROR: PRELOAD_SO must not be group/world-writable (mode=$_preload_perm)" >&2
    exit 1
  fi
  export LD_PRELOAD="$PRELOAD_SO"
fi
BIND_HOST="${BIND_HOST:-127.0.0.1}"
EXTRA_GATE_ARGS=()
if [[ "$BIND_HOST" != "127.0.0.1" && "$BIND_HOST" != "localhost" && "$BIND_HOST" != "::1" ]]; then
  if [[ -z "${LLAMA_GATE_PIN:-}" ]]; then
    echo "ERROR: Non-loopback BIND_HOST requires LLAMA_GATE_PIN for --api-key" >&2
    exit 1
  fi
  EXTRA_GATE_ARGS=(--api-key "$LLAMA_GATE_PIN")
fi
CMOE_ARGS=()
if (( CTX_SIZE > 262144 )); then
  CMOE_ARGS=(--cmoe 0)
fi
exec "$LLAMA_SERVER_BIN" -m "$MODEL_GGUF" --ple "$PLE_GGUF" \
  --host "$BIND_HOST" --port "$PORT" "${EXTRA_GATE_ARGS[@]}" \
  -ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU "${CMOE_ARGS[@]}" \
  --cache-ram 512 --cache-idle-slots -c "$CTX_SIZE" --flash-attn on -ctk q8_0 -ctv q4_0 \
  -b 1024 -ub 512 --jinja --metrics
