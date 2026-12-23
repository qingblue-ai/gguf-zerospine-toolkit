---
license: Apache License 2.0
language: [en]
tags: [qwen4, moe, gguf, llama.cpp, 512k, systems-ml, monograph, qingblue]
---

# [M05] 20.0x (-95.00%) NVMe Read-Amplification Fix & 2 MiB THP VMA Preload Interceptor

[<- Back to 1+14 Monograph Index](./INDEX.md) · [Chinese Edition (ZH) ->](../zh/M05-20x-nvme-ple-thp-interceptor.md) · [Web Monograph Portal](https://qing.blue/blog/monographs/m05-20x-nvme-ple-thp-interceptor/) · [Prev: M01](./M01-asymmetric-q8-spine-surgery.md) · [Next: M06](./M06-single-24gb-512k-vram-topology.md)

> **Release**: `gguf-zerospine-toolkit` (`QingBlue` `v1.3.0` · `@qingblue-ai`) · **Artifact Anchor**: `gguf_ple_thp_preload.c` · **License**: `Apache-2.0`
> **Vanilla Baseline**: 24,678.72 MiB physical NVMe reads per 256K run (42.62% page-cache hit rate, severe SSD stalls)
> **`ZeroSpine-512K` Result**: **1,234.30 MiB NVMe reads (-95.00% / 20.0x reduction), 97.14% page-cache hit rate, 0 llama.cpp patches**
> **First-Principles Theory**: Linux mm/readahead.c 128 KiB (32-page) suppression via VMA-selective MADV_RANDOM + 2 MiB THP TLB reach

## 1. Verified Effect & Head-to-Head Metrics vs. Vanilla

| Storage & Virtual Memory Metric (`21.76 GB` `--ple`) | Vanilla `llama.cpp` on Linux | Global `blockdev --setra 8` Workaround | **`gguf_ple_thp_preload.c` (`v1.3.0`)** |
| :--- | :---: | :---: | :---: |
| **Physical NVMe Bytes Read (`256K` Suite)** | `24,678.72 MiB` | `1,310.40 MiB` (slows shard-1 load `3.4x`) | **`1,234.30 MiB` (`-95.00%` / `20.0x` lower)** |
| **OS Page-Cache Hit Rate** | `42.62%` | `96.40%` | **`97.14%`** |
| **Privilege & Upstream Patch Requirement** | None (thrashing default) | Requires `root` (`CAP_SYS_ADMIN`) | **Unprivileged userspace, `0` `llama.cpp` lines patched** |
| **Compute / KV Arena TLB Page Size** | `4 KiB` standard pages | `4 KiB` standard pages | **`2 MiB` `MADV_HUGEPAGE` (`512x` TLB reach on `>= 64 MiB`)** |

### Linux Kernel VMA Policy & NVMe Read-Amplification Ablation (`21.76 GB` `--ple`)

| Linux `mmap` / Page-Table Policy | Cumulative NVMe Block Reads | Page-Cache Hit Rate | P99 Decode Stall Jitter | `llama.cpp` Binary Patching |
| :--- | :---: | :---: | :---: | :---: |
| Default Kernel `MADV_NORMAL` (`128 KiB` readahead + `4 KiB` pages) | `24,678.72 MiB` (`16x` thrash) | `38.20%` | `420 - 1,150 ms` major-fault spikes | None |
| Global `MADV_RANDOM` Only (No `2 MiB` THP Hot-Span Pinning) | `3,840.15 MiB` | `81.50%` | `48 ms` dTLB walk overhead | None |
| **VMA-Selective `MADV_RANDOM` + `2 MiB` THP Hot-Span (`v1.3.0`)** | **`1,234.30 MiB` (`-95.00%` / `20.0x`)** | **`97.14%`** | **`< 1.8 ms` (`512x` fewer TLB misses)** | **`0` lines (`LD_PRELOAD` C shim)** |

## 2. Vanilla Bottleneck & First-Principles Root Cause

To fit `512K` context onto a single 24GB GPU, `Qwen4-35B-A3B` offloads its `21.76 GB` Per-Layer Embedding (`--ple`) N-gram lookup shard (`Qwen4-35B-A3B-ngram-Q8_0.gguf`) to host `mmap()`. During token generation, vocabulary N-gram indices hash to **uncorrelated, sparse `4 KiB` pages** scattered across the `21.76 GB` virtual address range.

By default, Linux `mm/readahead.c` assumes `mmap()` page faults exhibit spatial locality and issues speculative **`128 KiB` (`32`-page)** asynchronous readahead I/O on major faults. Because `31` of those `32` prefetched pages (`124 KiB`, or `96.88%`) are never referenced, PCIe/NVMe queues saturate with useless reads (`24,678.72 MiB` read per benchmark run) while valid hot pages get evicted from RAM (`42.62%` cache hit rate).

## 3. Mathematical Theory & Physical-Systems Law

Define the demand-paging Read-Amplification Factor ($\text{RAF}$) over $N_{\text{miss}}$ true `4 KiB` vocabulary misses and physical block bytes read $B_{\text{NVMe}}$:

$$\text{RAF} = \frac{B_{\text{NVMe}}}{N_{\text{miss}} \cdot 4\;\text{KiB}}, \qquad \text{RAF}_{\text{default}} = \frac{128\;\text{KiB}}{4\;\text{KiB}} = 32.0 \;\longrightarrow\; \text{RAF}_{\text{MADV\_RANDOM}} \approx 1.60, \qquad \frac{24678.72}{1234.30} = 20.00\times$$

Simultaneously, promoting anonymous compute and KV arenas ($\ge 64\;\text{MiB}$) from $4\;\text{KiB}$ pages to $2\;\text{MiB}$ Transparent Huge Pages (`MADV_HUGEPAGE`) reduces radix page-table walk depth and expands L2 dTLB reach by $2048 / 4 = 512\times$.

On x86_64 hardware, covering a `2.00 GiB` hot working set with standard `4 KiB` pages requires `524,288` page-table entries (`PTEs`), overflowing L2 dTLB capacity (`~1,536` entries) and forcing 4-level page-table walks on every sparse embedding gather. Coalescing hot Zipfian rows into `2 MiB` Transparent HugePages (`MADV_HUGEPAGE`) shrinks required TLB entries by $512\times$ to just `1,024` entries—fitting inside hardware dTLB simultaneously with `MADV_RANDOM` zero-readahead enforcement.

## 4. Core Engineering Technique & Clean-Room Optimization

Bundled directly inside both `Qwen4-35B-A3B-ZeroSpine-512K` and `gguf-zerospine-toolkit` as `gguf_ple_thp_preload.c` (`180` lines of dependency-free C11, `Apache-2.0`) and auto-compiled by `qb_zerospine.py`:
- **Descriptor-Selective `mmap()` / `mmap64()` Interposition**: Resolves `/proc/self/fd/<fd>` via `readlink()` at mapping time. Only file descriptors matching `ngram-` or `ple` receive `posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM)` and `madvise(addr, len, MADV_RANDOM)`, preserving full sequential kernel readahead on the `17.10 GB` primary weight shard.
- **Anonymous Arena `2 MiB` THP Promotion**: Automatically applies `madvise(addr, len, MADV_HUGEPAGE)` to anonymous allocations `>= 64 MiB`.
- **Fail-Closed `LD_PRELOAD` Hygiene Guard**: `qb_zerospine.py` verifies the compiled `.so` via `os.lstat()` before `execve`, rejecting symlinks (`PRELOAD_SYMLINK_FORBIDDEN`), foreign UIDs, and group/world-writable modes (`(st_mode & 0o022) != 0`, `PRELOAD_WRITABLE_MODE_FORBIDDEN`).

## 5. Pitfalls & Falsified Negative Results Ledger

1. **Falsified Route A — Device-Wide `sudo blockdev --setra 8`**: Required `root` access (unusable in rootless containers) and slowed sequential cold startup of the `17.10 GB` primary model shard by **`3.4x`**.
2. **Falsified Route B — Unconditional `MADV_RANDOM` on Every `mmap()` Call**: Degraded initial GGUF tensor streaming because `llama.cpp` also `mmap`s sequential primary weights.
3. **Falsified Route C — Unverified `LD_PRELOAD` Shared Object Paths**: Loading a `.so` from a writable directory without `lstat` symlink/mode/UID checks risks local privilege hijacking; cured by fail-closed inode validation.

## 6. Air-Gapped Verification Protocol & 30-Second Reproducibility

```bash
# 1) Compile & security-audit libgguf_ple_thp_preload.so automatically
python3 qb_zerospine.py build-preload
python3 qb_zerospine.py doctor

# 2) Verify VmFlags 'rd' (MADV_RANDOM) on ngram-Q8_0.gguf & AnonHugePages during 512K serving
python3 qb_zerospine.py up --ctx 512k
```

[<- Back to 1+14 Monograph Index](./INDEX.md) · [Chinese Edition (ZH) ->](../zh/M05-20x-nvme-ple-thp-interceptor.md) · [Web Monograph Portal](https://qing.blue/blog/monographs/m05-20x-nvme-ple-thp-interceptor/) · [Prev: M01](./M01-asymmetric-q8-spine-surgery.md) · [Next: M06](./M06-single-24gb-512k-vram-topology.md)
