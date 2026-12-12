# gguf-zerospine-toolkit
### Zero-Overhead GGUF v3 `Q8_0`-Spine Surgical Patcher, Linux `--ple` `MADV_RANDOM` Accelerator (`-95%` NVMe Read Amp) & Clean-Room Sanitizer

**By 青蓝 (QingBlue · [@qingblue-ai](https://github.com/qingblue-ai) · [qing.blue](https://qing.blue))** · **Apache-2.0**

**Language**: **English** | [**简体中文 (`README_ZH.md`)**](./README_ZH.md) · [**▶ 96s Architecture Walkthrough (YouTube) →**](https://youtu.be/HKHZ6yNiJ9I)

Companion systems toolkit for [**`qingblue-ai/Qwen4-35B-A3B-ZeroSpine-256K`**](https://huggingface.co/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-256K) and the [**Interactive 256K–512K VRAM Workbench**](https://huggingface.co/spaces/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-Demo).

![QingBlue ZeroSpine Benchmarks & PLE Read Amplification](./assets/zerospine-hero-benchmarks.svg)

## What Problem Does This Toolkit Solve?

Running `35B-A3B` hybrid Gated-DeltaNet + MoE models with `20+ GiB` Per-Layer Embedding (`--ple`) N-gram tables at `256K–512K` context on consumer 24GB GPUs hits two severe systems bottlenecks:

1. **Linux Kernel `128 KiB` Sequential Readahead Thrashing (`20.0x` NVMe Read Amplification)**: When `llama.cpp` memory-maps a `20.27 GiB` `--ple` token table (`--lazy-mode on`), sparse token lookups trigger page faults across scattered 4 KiB pages. Linux's default `mm/readahead.c` speculatively fetches `128 KiB` (`32` pages) per fault, polluting page cache and generating **`24,678.72 MiB` of physical NVMe reads** during a `256K` benchmark pass (`42.62%` page-cache hit rate).
2. **Low-Bit (`3.5 bpw`) LoRA Merge Collapse vs. Runtime `--lora` GEMV Tax**: Merging an `r=96` reasoning/anti-slop adapter directly into `IQ3_S` (`3.50 bpw`) weights destroys fine-grained singular directions, whereas keeping dual `--lora` adapters unmerged at runtime costs `-10` to `-14 tok/s` every decode step.

`gguf-zerospine-toolkit` solves both in pure C and streaming O(1)-RAM Python without modifying `llama.cpp` source code:

| Component | File | Physical Mechanism & Measured Gain |
| :--- | :--- | :--- |
| **1. PLE `MADV_RANDOM` + Arena THP Preload** | `gguf_ple_thp_preload.c` | Intercepts `mmap()`/`open()` via `LD_PRELOAD`: applies `POSIX_FADV_RANDOM` + `MADV_RANDOM` exclusively to `*-ngram-*.gguf` / `--ple` VMAs while applying `MADV_HUGEPAGE` (`2 MiB` THP) to large anonymous KV/compute arenas. Cuts `256K` physical NVMe reads **`24,678.72 MiB -> 1,234.30 MiB` (`-95.00%` / `20.0x`)** and lifts PLE page-cache hit rate **`42.617% -> 97.141%`**. |
| **2. Streaming O(1)-RAM GGUF v3 `Q8_0`-Spine Patcher** | `gguf_q8_spine_patcher.py` | Streams GGUF v3 tensors in O(1) host RAM: promotes `74` sub-8-bit Spine tensors to native `Q8_0` (`+462.75 MiB`), fuses `r=96` LoRA deltas across `250` always-active Spine matrices + `Q6_K` null-space `lm_head`, and copies all `256` routed `IQ3_S` experts **bit-for-bit untouched** (`0`-byte drift). |
| **3. 13-gram + Shannon-Entropy Clean-Room Sanitizer** | `cleanroom_dataset_sanitizer.py` | Enforces exact 13-gram holdout decontamination, MinHash near-duplicate removal, private RFC1918/topology OPSEC filtering, and high-entropy token quarantine before public SFT/RLVR recipe export. |
| **4. 256K–512K Single-24GB / Dual-V100 Launcher** | `run_llama_server_512k.sh` | Turnkey `llama-server` launcher configuring Hadamard `Q8_0/Q4_0` KV cache, `--ctx-size-draft 16384` MTP ring buffer, and `--cmoe 0` pure-GPU `512K` execution (`20.08 GiB` VRAM). |

## Quick Start

### 1. Build & Verify `libgguf_ple_thp_preload.so`
```bash
make
# Launch 256K-512K llama-server with -95% NVMe read amplification
LD_PRELOAD=./libgguf_ple_thp_preload.so ./run_llama_server_512k.sh
```

### 2. Bake a Zero-LoRA `Q8_0`-Spine Surgical GGUF in O(1) RAM
```bash
python3 gguf_q8_spine_patcher.py --help
```

### 3. Sanitize & Decontaminate Public JSONL Recipes Against Holdout Benchmarks
```bash
python3 cleanroom_dataset_sanitizer.py --help
```

## Upstream `llama.cpp` Contribution Notes

See [`LLAMACPP_UPSTREAM_PR.md`](./LLAMACPP_UPSTREAM_PR.md) for our minimal native patch proposal adding automatic `MADV_RANDOM` hint wiring to `--ple` memory mappings inside `llama-mmap.cpp`.

## License & Citation

 Apache-2.0 (`LICENSE` & `NOTICE`). Developed by **青蓝 (QingBlue · [@qingblue-ai](https://github.com/qingblue-ai))**.
