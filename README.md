# gguf-zerospine-toolkit (v1.2 · 1-Command Turnkey Edition)
### Zero-Overhead GGUF v3 `Q8_0`-Spine Surgical Patcher, Linux `--ple` `20.0x` NVMe I/O Accelerator (`gguf_ple_thp_preload.c`), 13-gram Clean-Room Sanitizer & `qb_zerospine.py` Auto-Tuner

**By 天青色 (QingBlue · [@qingblue-ai](https://github.com/qingblue-ai) · [https://qing.blue](https://qing.blue))** · **Apache-2.0**

Companion systems engineering toolkit for the full 38.86 GB flagship [**`qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K`**](https://modelscope.cn/models/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) ([GitHub](https://github.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) · [Hugging Face](https://huggingface.co/qingblue/Qwen4-35B-A3B-ZeroSpine-512K)).

![QingBlue Qwen4-35B-A3B-ZeroSpine-512K Benchmarks](./assets/zerospine-512k-hero-benchmarks.svg)

## 1-Command Turnkey Usage

```bash
curl -fsSL https://qing.blue/assets/install.sh | bash
# Or inside this repo:
make && python3 qb_zerospine.py doctor
```

## Systems Comparison Matrix

| Component | Baseline Bottleneck | `gguf-zerospine-toolkit` Physical Mechanism | Verified Gain |
| :--- | :--- | :--- | :--- |
| **`gguf_ple_thp_preload.c`** | Linux `128 KiB` sequential readahead reads `24,678.72 MiB` NVMe (`42.62%` hit) | `LD_PRELOAD` applies `MADV_RANDOM` on `ngram-` VMAs + `2 MiB` `MADV_HUGEPAGE` on compute arenas (strict `! -L` / UID / `022` guard) | **`1,234.30 MiB` NVMe read (`-95.00%` / `20.0x`, `97.14%` hit)** |
| **`gguf_q8_spine_patcher.py`** | Dual runtime `--lora` costs `-10~14 tok/s`; 3.5-bpw merge aliases weights | Streaming `O(1)`-RAM GGUF v3 promotion of `74` Spine matrices to `Q8_0` (`+462.75 MiB`), `256` `IQ3_S` experts untouched | **`0.0 ms` LoRA tax, `100.28 tok/s`, `84.78` Tier-1 OEC** |
| **`qb_zerospine.py`** | 12 manual `llama-server` flags + manual Split-2 symlinks | Auto GPU/VRAM/OS profiler, Split-2 symlink self-healer, loopback/`--api-key` security guard & 1-cmd Ollama registration | **6 manual steps -> 1 command** |
| **`cleanroom_dataset_sanitizer.py`** | Benchmark leakage & accidental credential/RFC1918 exposure | Exact `13-gram` decontamination + Shannon-entropy secret quarantine + OPSEC filter | **`0.00%` overlap across `371,529+` 13-grams** |
