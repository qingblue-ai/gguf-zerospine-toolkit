---
license: Apache License 2.0
language: [en]
tags: [qwen4, moe, gguf, llama.cpp, 512k, systems-ml, monograph, qingblue]
---

# [M06] Single-24GB Pure-GPU 512K (20.08 GiB) VRAM Topology & Asymmetric Phase-Safe KV Cache

[<- Back to 1+14 Monograph Index](./INDEX.md) · [Chinese Edition (ZH) ->](../zh/M06-single-24gb-512k-vram-topology.md) · [Web Monograph Portal](https://qing.blue/blog/monographs/m06-single-24gb-512k-vram-topology/) · [Prev: M05](./M05-20x-nvme-ple-thp-interceptor.md) · [Next: M09](./M09-cortex-lite-kv-splice-exoskeleton.md)

> **Release**: `gguf-zerospine-toolkit` (`QingBlue` `v1.3.0` · `@qingblue-ai`) · **Artifact Anchor**: `run_llama_server_512k.sh` · **License**: `Apache-2.0`
> **Vanilla Baseline**: FP16 KV overflows 24GB past 48K; symmetric q4_0 Keys blur 256K+ RoPE line pointers; full-param DPO loops >100K
> **`ZeroSpine-512K` Result**: **512K (524,288) pure-GPU in 20.08 GiB VRAM (74.8-88.5 tok/s); 256K in 18.92 GiB (82.1-100.3 tok/s)**
> **First-Principles Theory**: Hybrid Gated-DeltaNet O(1) recurrent state + asymmetric RoPE Key (q8_0) vs Value (q4_0) error propagation

## 1. Verified Effect & Head-to-Head Metrics vs. Vanilla

| Hardware Tier & Profile (`qb_zerospine.py`) | Context Window | Measured Peak VRAM | Measured Decode Speed | Headroom / Stability |
| :--- | :---: | :---: | :---: | :---: |
| **1x 24GB GPU** (`single_24gb_512k`, RTX 3090/4090/L4) | **`512K` (`524,288`)** | **`20.08 GiB`** | **`74.8 - 88.5 tok/s`** | **`3.92 GiB` free VRAM (`0` PCIe layer spill)** |
| **1x 24GB GPU** (`pure_gpu_256k`, fast resident tier) | **`256K` (`262,144`)** | **`18.92 GiB`** | **`82.1 - 100.3 tok/s`** | **`5.08 GiB` free VRAM (`82.65` Tier-0 OEC)** |
| **2x 16GB Tesla V100** (`dual_16gb_512k`, 4-6 slots) | **`512K - 640K` (`q4_0` KV)** | **`29.45 GiB` total** | **`105.95 - 142.63 tok/s`** | **Multi-slot speculative burst (`M07`)** |
| **Apple Silicon Unified** (M1/M2/M3/M4 32GB+) | **`256K` (`262,144`)** | **`19.40 GiB` Unified** | **`45.0 - 78.0 tok/s`** | **Metal unified memory residency** |

### Live `452,005`-Token 3-Hop Repository Bug-Repair Proof (`Tier-2` `multihop_512k_cmoe0`)

| Context Tier & KV Precision Topology | Real Prompt Tokens | Peak GPU VRAM (`n_cpu_moe=0`) | Sustained Decode Speed | `bwrap` 3-Hop Repo Unit Test |
| :--- | :---: | :---: | :---: | :---: |
| Standard `FP16` KV Cache on `1x 24GB` GPU | Crashes at `~112K` | `> 24.00 GiB` (`CUDA_OOM`) | `0.0 tok/s` (Aborted) | Failed (OOM) |
| `256K` Asymmetric `Key(q8_0)/Value(q4_0)` (`Tier-2`) | `232,547` tokens | **`18.922 GiB`** (`5.08 GiB` headroom) | **`82.10 - 96.4 tok/s`** (`86.83%` MTP) | **`VERIFIED_PASS` (`rc=0`)** |
| **`512K` Pure-GPU Zero-CPU-MoE (`Tier-2` `cmoe=0`)** | **`452,005` tokens** | **`20.084 GiB`** (`3.92 GiB` headroom) | **`60.65 - 88.5 tok/s`** (`78.52%` MTP) | **`VERIFIED_PASS` (`rc=0`)** |

## 2. Vanilla Bottleneck & First-Principles Root Cause

Running a 35B-parameter coding model at `512K` (`524,288` tokens) on a single consumer 24GB GPU normally fails across three memory ceilings:
1. **PLE Table Residency Explosion**: Loading `38.86 GB` (`17.10 GB` backbone + `21.76 GB` PLE N-gram table) directly into GPU memory is physically impossible on a 24GB card.
2. **Symmetric Low-Bit KV Precision Loss**: Compressing both Keys and Values to `4-bit` (`-ctk q4_0 -ctv q4_0`) shrinks KV memory, but `4-bit` quantization noise on Keys distorts high-frequency RoPE phase inner products at `256K–512K` distances, degrading exact cross-file line-number lookup.
3. **Transient Compute Scratchpad Spikes**: Default MoE routing buffers and large `-ub` micro-batches allocate multi-GiB temporary workspaces that push a `20 GiB` steady-state model over the `24.00 GiB` hardware cliff during prompt prefill.

## 3. Mathematical Theory & Physical-Systems Law

In `Qwen4-35B-A3B`'s hybrid architecture, $N_{\text{GDN}}$ Gated-DeltaNet layers maintain fixed $O(1)$ recurrent state matrices $S_t$ independent of sequence length $L$, leaving linear-in-$L$ KV growth solely on the $N_{\text{Attn}}$ full-attention layers:

$$M_{\text{VRAM}}(L) = M_{\text{backbone}} + N_{\text{GDN}} M_{\text{state}} + N_{\text{Attn}} L \cdot d_{\text{kv}} \left(\frac{b_{K} + b_{V}}{8}\right) + M_{\text{scratch}}(u)$$

For attention score $s_{m,n} = \frac{1}{\sqrt{d}} \langle R_{\theta,m} q_m, R_{\theta,n} (k_n + \epsilon_K) \rangle$, Key quantization error $\epsilon_K$ is amplified exponentially inside $\operatorname{softmax}(s_{m,:})$ across $524,288$ competing positions, whereas Value error $\epsilon_V$ enters linearly as $\sum_n \alpha_{m,n} \epsilon_{V,n}$ with variance damped by $\sum_n \alpha_{m,n}^2 \le 1$. Choosing asymmetric $b_K = 8$ (`q8_0`) and $b_V = 4$ (`q4_0`) cuts KV footprint by **`62.5%`** vs FP16 (`6.0 bpw` average) while keeping RoPE pointer phase crisp.

Crucially, `Qwen4-35B-A3B`'s hybrid topology dedicates `30` out of `40` layers to constant-memory Gated-DeltaNet linear recurrence ($O(d_k d_v)$ state independent of sequence length $L$) and only `10` layers (`2` KV heads of dimension `256` each) to full RoPE softmax attention. Consequently, even at $L = 524,288$ tokens, the entire KV cache occupies less than `3.25 GiB` under `Key(q8_0)/Value(q4_0)` or calibrated `q4_0`, allowing `17.10 GB` ZeroSpine weights + `512K` KV + compute scratch buffers to fit comfortably inside **`20.084 GiB`** on a single consumer 24GB card with `n_cpu_moe = 0`.

## 4. Core Engineering Technique & Clean-Room Optimization

Wired end-to-end in `run_llama_server_512k.sh` and `qb_zerospine.py` (`build_server_invocation`):
- **Split Residency via `-ot per_layer_token_embd=CPU`**: Pins `100%` of transformer/MoE compute layers (`-ngl 99`) in GPU VRAM while mapping the `21.76 GB` PLE table in host RAM backed by `M05`'s `20.0x` `MADV_RANDOM` interceptor (`0 GiB` GPU VRAM spent on N-gram tables).
- **Phase-Safe Asymmetric KV (`-ctk q8_0 -ctv q4_0 -fa on`)**: Pairs `Q8_0` Keys with `Q4_0` Values inside fused Flash-Attention kernels.
- **Workspace Envelope Lock (`--cmoe 0 -b 4096 -ub 1024`)**: Bounds transient Flash-Attention and MoE expert scratchpads so full `524,288`-token prefill stabilizes at **`20.08 GiB` VRAM**.

## 5. Pitfalls & Falsified Negative Results Ledger

1. **Falsified Route A — Symmetric `-ctk q4_0 -ctv q4_0` on Single-24GB**: Saved `~0.9 GiB` extra VRAM (already unneeded at `20.08 GiB`) at the cost of measurable `256K+` cross-file symbol/line pointer retrieval blur.
2. **Falsified Route B — Partial Layer Offloading (`-ngl 30`) with GPU PLE**: Caused per-token PCIe ping-pong synchronization that collapsed generation speed from `88.5 tok/s` below `7 tok/s`.
3. **Falsified Route C — Unconstrained Full-Param DPO on Hybrid Backbone**: Degraded Gated-DeltaNet decay eigenvalues (`> 1.38`), causing degenerate repetition loops beyond `100K` context (`cured via M01 + M03 <= 1.15 spectral clamp`).

## 6. Air-Gapped Verification Protocol & 30-Second Reproducibility

```bash
# 1) Inspect auto-detected VRAM tier & generated 512K invocation flags without starting server
python3 qb_zerospine.py detect-hw
python3 qb_zerospine.py up --ctx 512k --dry-run

# 2) Launch pure-GPU 512K server (20.08 GiB peak VRAM on 1x 24GB GPU)
python3 qb_zerospine.py up --ctx 512k
```

[<- Back to 1+14 Monograph Index](./INDEX.md) · [Chinese Edition (ZH) ->](../zh/M06-single-24gb-512k-vram-topology.md) · [Web Monograph Portal](https://qing.blue/blog/monographs/m06-single-24gb-512k-vram-topology/) · [Prev: M05](./M05-20x-nvme-ple-thp-interceptor.md) · [Next: M09](./M09-cortex-lite-kv-splice-exoskeleton.md)
