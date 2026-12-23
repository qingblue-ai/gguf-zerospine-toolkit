# Upstream PR Proposal for `ggml-org/llama.cpp`

## Title
`mmap / server: eliminate 128 KiB kernel readahead thrashing on --ple N-gram VMA (-95% NVMe reads) & isolate per-slot ctx_dft under --kv-unified`

## Motivation & Empirical Benchmarks (Dual V100 32GB & Single L4 24GB, 256K–512K Context)
1. **`--ple` Demand-Paged N-Gram Thrashing (`POSIX_FADV_RANDOM` + `MADV_RANDOM`)**:
   - `Qwen4-35B-A3B` maps a `21.76 GB` (`20.27 GiB`) `ngram-Q8_0.gguf` file via `--ple`. Accesses during token lookup are sparse random row gathers.
   - Under default Linux VMA readahead (`128 KiB` sequential window), a `256K` prefill triggers **`24,678.72 MiB` of physical NVMe reads** with only a **`42.62%` page-cache hit rate**.
   - Advising the `--ple` file descriptor and VMA with `POSIX_FADV_RANDOM` + `MADV_RANDOM` (`VmFlags: rr`) while keeping `MADV_HUGEPAGE` on `>= 64 MiB` anonymous compute/KV arenas drops physical NVMe reads to **`1,234.30 MiB` (`-95.00%` / `20.0x` reduction)** and lifts PLE hit rate to **`97.14%`** (`96.03%` at `384K`).
2. **Per-Slot Draft Context Quota Isolation under `--kv-unified` + `--ctx-size-draft`**:
   - Computing per-slot sliding draft window via total pool `llama_n_ctx_seq(ctx_dft)` instead of `llama_n_ctx(ctx_dft) / max(1, llama_n_seq_max(ctx_dft))` causes draft KV starvation when `n_parallel > 1` at `384K–512K`.
   - Isolating `32,768` draft tokens per slot (`131,072` total across 4 slots) sustains `90.9%–93.9%` MTP acceptance at `503K` active tokens (`200 OK` across all 4 slots).
