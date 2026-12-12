# gguf-zerospine-toolkit

Zero-overhead GGUF v3 `Q8_0`-Spine LoRA baking, Linux `--ple` `MADV_RANDOM` preload accelerator (`-95%` NVMe physical read amplification at 256K–512K context), and 13-gram clean-room dataset decontamination tools.

## Quick Start
```bash
make test
LD_PRELOAD=./libgguf_ple_thp_preload.so ./run_llama_server_512k.sh
```
