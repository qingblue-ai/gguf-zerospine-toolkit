---
tasks:
- text-generation
license: Apache License 2.0
language: [zh, en]
tags: [qwen4, gguf, llama.cpp, 512k, cortex-lite, nvme, thp, preload, qingblue]
---

# gguf-zerospine-toolkit (v1.3.0 · 可发布中央大脑外骨骼与 7×24 生产系统加速工具箱)
### 零依赖 `Cortex-Lite v1.3.1` 同槽外骨骼 (`qb_cortex_lite.py`) · `--ple` `20.0x` 固态读放大抑制 (`gguf_ple_thp_preload.c`) · `O(1)` 内存 `Q8_0` 脊柱烘焙器与 `qb_zerospine.py` 一键自适应启动器

**出品：QingBlue ([@qingblue-ai](https://github.com/qingblue-ai) · [https://qing.blue](https://qing.blue))** · **Apache-2.0**

[**ModelScope 官方仓 →**](https://modelscope.cn/models/qingblue-ai/gguf-zerospine-toolkit) · [**512K 完整旗舰主仓 `Qwen4-35B-A3B-ZeroSpine-512K` →**](https://modelscope.cn/models/qingblue-ai/Qwen4-35B-A3B-ZeroSpine-512K) · [**GitHub 源码仓 →**](https://github.com/qingblue-ai/gguf-zerospine-toolkit) · [**Hugging Face 仓 →**](https://huggingface.co/qingblue-ai/gguf-zerospine-toolkit) · [**M09 外骨骼单行本 →**](./docs/zh/M09-cortex-lite-kv-splice-exoskeleton.md) · [**内置单行本索引 (`docs/zh/INDEX.md`) →**](./docs/zh/INDEX.md) · [**1+14 官网技术专栏 →**](https://qing.blue/blog/monographs/) · [**English (`README_EN.md`) →**](./README_EN.md)

![QingBlue Qwen4-35B-A3B-ZeroSpine-512K Benchmarks](./assets/zerospine-512k-hero-benchmarks.svg)

## 一、 一键开箱与编译启用

```bash
curl -fsSL https://qing.blue/assets/install.sh | bash
# 或在本仓库目录内直接编译 C 预加载加速库并启动 512K + Cortex-Lite v1.3.1 单跳自修：
make && python3 qb_zerospine.py up --ctx 512k --with-cortex --verify-one-hop
```

## 二、 核心系统组件与实测收益矩阵

| 核心组件 | 原始瓶颈 | `gguf-zerospine-toolkit` 物理根治机制 | 实盘验真收益 |
| :--- | :--- | :--- | :--- |
| **`qb_cortex_lite.py` (`v1.3.1`)** | 裸跑进位漂移 (`78.13%`)、长思考挤压输出、公开样例0失分 | 零依赖同槽 `Token-198` `bwrap` 算术热拼接 + 零真值公开样例冒烟单跳有界自修 | **算术 `96.88%`、`HE+ 93.29%`、`LCBv6 61.22%` (`Easy 100.0%`)、`RULER 512K 100.0%` (`509.60x`)** |
| **`gguf_ple_thp_preload.c`** | Linux 默认顺序预读导致 `256K` 物理读取 `24,678.72 MiB` | `LD_PRELOAD` 对 `ngram-` VMA 注入 `MADV_RANDOM` 并对计算区启用 `2 MiB` 大页（严格校验 `! -L` / 同 UID / `022`） | **物理固态读取压降至 `1,234.30 MiB`（`-95.00%` / `20.0x`，命中率 `97.14%`）** |
| **`gguf_q8_spine_patcher.py`** | 运行期挂载双 `--lora` 损耗 `-10~14 tok/s` | `O(1)` 内存流式将 `74` 个常驻脊柱矩阵升维至 `Q8_0` 原位融合，`256` 专家零改动 | **`0.0 ms` LoRA 损耗、`100.28 tok/s`、Tier-1 `84.78` OEC** |
| **`qb_zerospine.py`** | 手敲 12 项参数、分片软链易漏、端口竞态抢占 | 硬件显存自动探针、分片软链自愈、无依赖原生 HTTPS Range 断点续传与 `>=72-bit` 鉴权护栏 | **6 步手工操作收敛为 1 条命令** |
| **`cleanroom_dataset_sanitizer.py`** | 评测集 13-gram 污染与高熵凭据/内网拓扑误泄 | 精确 `13-gram` 去污 + 香农熵凭据隔离 + OPSEC 净室扫描 | **`371,529+` 13-gram 零碰撞 (`0.00%`)** |
