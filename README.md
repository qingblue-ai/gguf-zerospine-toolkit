# gguf-zerospine-toolkit (by 天青色 QingBlue · @qingblue-ai)

Zero-overhead GGUF v3 `Q8_0`-Spine LoRA baking, Linux `--ple` `MADV_RANDOM` preload accelerator (`-95%` NVMe physical read amplification at 256K–512K context), GGUF Split-2 self-healing loader (`setup_gguf_shards.sh`), and 13-gram clean-room dataset decontamination tools.

- **Portal**: [https://qing.blue](https://qing.blue)
- **Flagship Weights**: [Hugging Face](https://huggingface.co/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-256K) · [ModelScope 魔搭直连](https://modelscope.cn/models/chrislwp/Qwen4-35B-A3B-ZeroSpine-256K)

## Quick Start
```bash
make test
bash ./setup_gguf_shards.sh
LD_PRELOAD=./libgguf_ple_thp_preload.so ./run_llama_server_512k.sh
```
