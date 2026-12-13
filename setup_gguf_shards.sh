#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
if [[ ! -f "Qwen4-35B-A3B-ngram-Q8_0.gguf" ]]; then echo "MISSING_COMPANION_GGUF:Qwen4-35B-A3B-ngram-Q8_0.gguf" >&2; exit 2; fi
ln -sfn "Qwen4-35B-A3B-ngram-Q8_0.gguf" "Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00002-of-00002.gguf"
echo "GGUF_SPLIT_SHARDS_READY:Qwen4-35B-A3B-ZeroSpine-256K-IQ3_S-00001-of-00002.gguf"
