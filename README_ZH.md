# gguf-zerospine-toolkit（青蓝 QingBlue 官方中文文档）
### GGUF v3 零内存开销 `Q8_0` 脊柱流式手术器 + Linux `llama.cpp --ple` `MADV_RANDOM` 20 倍 SSD 减负预加载库 + 13-gram 净室去污工具包

**出品：青蓝 (QingBlue · [@qingblue-ai](https://github.com/qingblue-ai) · [qing.blue](https://qing.blue))** · **Apache-2.0**

**语言**：[**English (`README.md`)**](./README.md) | **简体中文** · [**▶ YouTube 96 秒原理拆解 (EN) →**](https://youtu.be/HKHZ6yNiJ9I) · [**▶ 抖音中文竖屏实测解说 →**](https://www.douyin.com/video/7718471746860485929)

配套旗舰模型：[**`qingblue-ai/Qwen4-35B-A3B-ZeroSpine-256K`**](https://huggingface.co/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-256K) · 在线显存计算器：[**Interactive 256K–512K VRAM Workbench**](https://huggingface.co/spaces/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-Demo)

![QingBlue ZeroSpine Benchmarks & PLE Read Amplification](./assets/zerospine-hero-benchmarks.svg)

## 一、 解决哪两大底层痛点？

1. **根治 `llama.cpp --ple` 触发的 Linux 内核 `128 KiB` 顺序预读狂读固态硬盘（物理读取暴降 `95.00%` / `20.0x`）**：当 `llama.cpp` 以 `mmap` (`--lazy-mode on`) 按需分页加载 `20.27 GiB` 的 `--ple` 词表时，稀疏 Token 缺页中断会误导 Linux `mm/readahead.c` 每次预读 `128 KiB`（32 页），导致单轮 `256K` 推理狂读 **`24,678.72 MiB` NVMe 固态数据**（页缓存命中率仅 `42.62%`）。本仓 `180` 行 C 语言 `gguf_ple_thp_preload.c` 通过 `LD_PRELOAD` 精准对 `*-ngram-*.gguf` 施加 `POSIX_FADV_RANDOM + MADV_RANDOM`，并对大块匿名 KV 内存池开启 `2 MiB` 透明大页（`MADV_HUGEPAGE`），**无需修改 `llama.cpp` 一行源码**即可将物理读压降至 **`1,234.30 MiB`**（命中率升至 **`97.14%`**）。
2. **O(1) 内存流式烘焙 GGUF v3 `Q8_0` 脊柱与代码零空间输出头**：`gguf_q8_spine_patcher.py` 逐张量流式重写 GGUF v3，将 `74` 个核心脊柱矩阵升维至 `Q8_0` 并原位融合 `r=96` LoRA 增量，同时保持 `256` 个 `IQ3_S` 路由专家 **0 字节改动**。

## 二、 30 秒编译与使用

```bash
# 1. 编译 C 预加载加速库 libgguf_ple_thp_preload.so
make

# 2. 挂载预加载库启动 256K-512K llama-server（即插即用，通杀所有 llama.cpp --ple 模型！）
LD_PRELOAD=./libgguf_ple_thp_preload.so ./run_llama_server_512k.sh
```

向上游 `llama.cpp` 提交原生 `MADV_RANDOM` 补丁的最小改动方案详见 [`LLAMACPP_UPSTREAM_PR.md`](./LLAMACPP_UPSTREAM_PR.md)。
