---
tasks:
- text-generation
license: Apache License 2.0
language: [en]
tags: [qwen4, gguf, llama.cpp, 512k, cortex-lite, nvme, thp, preload, qingblue]
---

# gguf-zerospine-toolkit (v1.3.0 · Central-Brain Exoskeleton & Real-Production Systems Suite)
### Publishable `Cortex-Lite` Central-Brain Exoskeleton (`qb_cortex_lite.py`), GGUF v3 `Q8_0`-Spine Patcher, Linux `--ple` `20.0x` NVMe Accelerator (`gguf_ple_thp_preload.c`), 13-gram Clean-Room Sanitizer & `qb_zerospine.py` Auto-Tuner

**By QingBlue ([@qingblue-ai](https://github.com/qingblue-ai) · [https://qing.blue](https://qing.blue))** · **Apache-2.0**

Companion neuro-symbolic & production systems toolkit for the full 38.86 GB flagship [**`qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K`**](https://modelscope.cn/models/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) ([GitHub](https://github.com/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) · [Hugging Face](https://huggingface.co/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) · [**M09 Central-Brain Monograph ->**](./docs/en/M09-cortex-lite-kv-splice-exoskeleton.md) · [**Bundled Monographs (EN) ->**](./docs/en/INDEX.md) · [**Monographs (ZH) ->**](./docs/zh/INDEX.md) · [**Chinese Edition (`README_ZH.md`) ->**](./README_ZH.md) · [**Full 1+14 Web Suite ->**](https://qing.blue/blog/monographs/)).

![QingBlue Qwen4-35B-A3B-ZeroSpine-512K Benchmarks](./assets/zerospine-512k-hero-benchmarks.svg)

## 1-Command Turnkey Usage

```bash
curl -fsSL https://qing.blue/assets/install.sh | bash
# Or inside this repo (build 20x C preload + launch 512K with Cortex-Lite v1.3.1 1-hop self-repair):
make && python3 qb_zerospine.py up --ctx 512k --with-cortex --verify-one-hop
```

## Systems Comparison Matrix

| Component | Baseline Bottleneck | `gguf-zerospine-toolkit` Physical Mechanism | Verified Gain |
| :--- | :--- | :--- | :--- |
| **`qb_cortex_lite.py` (`v1.3.1`, `2,029` LOC)** | Raw `78.13%` carry drift; long `<think>` starves output; `id_slot=-1` & split-SSE `</think>` desync | `0`-dep Central-Brain exoskeleton: LIFO `PinnedSlotArbiter`, Token-198 `bwrap` AST math splice, zero-oracle public-sample `bwrap` smoke (`49/49` parity) + bounded-CoT 1-hop repair | **`96.88%` Math (vs `87.50%`), `HE+ 93.29%`, `LCBv6 61.22%` (`Easy 100.0%`), `RULER 100.0%` (`509.60x`)** |
| **`gguf_ple_thp_preload.c`** | Linux `128 KiB` sequential readahead reads `24,678.72 MiB` NVMe (`42.62%` hit) | `LD_PRELOAD` applies `MADV_RANDOM` on `ngram-` VMAs + `2 MiB` `MADV_HUGEPAGE` on compute arenas (strict `! -L` / UID / `022` guard) | **`1,234.30 MiB` NVMe read (`-95.00%` / `20.0x`, `97.14%` hit)** |
| **`gguf_q8_spine_patcher.py`** | Dual runtime `--lora` costs `-10~14 tok/s`; 3.5-bpw merge aliases weights | Streaming `O(1)`-RAM GGUF v3 promotion of `74` Spine matrices to `Q8_0` (`+462.75 MiB`), `256` `IQ3_S` experts untouched | **`0.0 ms` LoRA tax, `100.28 tok/s`, `84.78` Tier-1 OEC** |
| **`qb_zerospine.py`** | 12 manual `llama-server` flags + manual Split-2 symlinks + TOCTOU port steals | Auto GPU/VRAM/OS profiler, Split-2 symlink self-healer, 6-attempt `--with-cortex` supervisor, `>=72-bit` LAN PIN guard & 1-cmd Ollama | **6 manual steps -> 1 command** |
| **`cleanroom_dataset_sanitizer.py`** | Benchmark leakage & accidental credential/RFC1918 exposure | Exact `13-gram` decontamination + Shannon-entropy secret quarantine + OPSEC filter | **`0.00%` overlap across `371,529+` 13-grams** |
