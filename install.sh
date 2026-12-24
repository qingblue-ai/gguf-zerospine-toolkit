#!/usr/bin/env bash
# QingBlue (@qingblue-ai · https://qing.blue)
# 1-Command Turnkey Bootstrapper for Qwen4-35B-A3B-ZeroSpine-512K (Full 38.86 GB Edition)
set -euo pipefail
TARGET_DIR="${QB_ZEROSPINE_DIR:-./Qwen4-35B-A3B-ZeroSpine-512K}"
MIRROR="${QB_MIRROR:-auto}"
ACTION="${QB_ACTION:-doctor}"
_qb_fetch() {
  curl -fsSL --connect-timeout 6 "https://qing.blue/assets/$1" -o "./$1" 2>/dev/null \
    || curl -fsSL --connect-timeout 8 "https://modelscope.cn/models/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K/resolve/master/$1" -o "./$1" 2>/dev/null \
    || curl -fsSL "https://raw.githubusercontent.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K/main/$1" -o "./$1"
}
mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"
echo "[QingBlue] Preparing Qwen4-35B-A3B-ZeroSpine-512K workspace in $(pwd) ..."
for _f in qb_zerospine.py qb_cortex_lite.py gguf_ple_thp_preload.c; do
  if [[ ! -f "./$_f" ]]; then _qb_fetch "$_f"; fi
done
chmod 0755 ./qb_zerospine.py ./qb_cortex_lite.py
python3 ./qb_zerospine.py build-preload --dir .
if [[ "$ACTION" == "pull" || "$ACTION" == "up" ]]; then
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
