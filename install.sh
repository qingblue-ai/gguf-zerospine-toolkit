#!/usr/bin/env bash
# QingBlue (@qingblue-ai · https://qing.blue)
# 1-Command Turnkey Bootstrapper for Qwen4-35B-A3B-ZeroSpine-512K (Full 38.86 GB Edition)
set -euo pipefail
TARGET_DIR="${QB_ZEROSPINE_DIR:-./Qwen4-35B-A3B-ZeroSpine-512K}"
MIRROR="${QB_MIRROR:-auto}"
ACTION="${QB_ACTION:-doctor}"
mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"
echo "[QingBlue] Preparing Qwen4-35B-A3B-ZeroSpine-512K workspace in $(pwd) ..."
if [[ ! -f "./qb_zerospine.py" ]]; then
  curl -fsSL "https://raw.githubusercontent.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K/main/qb_zerospine.py" -o ./qb_zerospine.py
  chmod 0755 ./qb_zerospine.py
fi
if [[ ! -f "./qb_cortex_lite.py" ]]; then
  curl -fsSL "https://raw.githubusercontent.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K/main/qb_cortex_lite.py" -o ./qb_cortex_lite.py
  chmod 0755 ./qb_cortex_lite.py
fi
if [[ ! -f "./gguf_ple_thp_preload.c" ]]; then
  curl -fsSL "https://raw.githubusercontent.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K/main/gguf_ple_thp_preload.c" -o ./gguf_ple_thp_preload.c
fi
python3 ./qb_zerospine.py build-preload --dir .
if [[ "$ACTION" == "pull" || "$ACTION" == "up" ]]; then
  if ! command -v modelscope >/dev/null 2>&1 && [[ "$MIRROR" != "hf" ]]; then
    python3 -m pip install -q -U modelscope
  fi
  python3 ./qb_zerospine.py pull --dir . --mirror "$MIRROR"
fi
python3 ./qb_zerospine.py doctor --dir .
echo "======================================================================"
echo " QingBlue Qwen4-35B-A3B-ZeroSpine-512K (v1.3.0) Ready!"
echo " 1) Pull full 38.86 GB weights : python3 qb_zerospine.py pull"
echo " 2) Start 512K + Cortex-Lite   : python3 qb_zerospine.py up --ctx 512k --with-cortex --verify-one-hop"
echo " 3) Register in Ollama         : python3 qb_zerospine.py ollama"
echo "======================================================================"
if [[ "$ACTION" == "up" ]]; then
  exec python3 ./qb_zerospine.py up --dir . --ctx "${QB_CTX:-auto}"
fi
