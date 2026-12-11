<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/banner-light.svg">
    <img alt="qwen4-rtx5060-turbo" src="./docs/assets/banner-light.svg" width="68%">
  </picture>
</p>

<h3 align="center">
Run the 57B Qwen4-35B-A3B model on an 8 GB consumer GPU — at desktop speed, with zero accuracy loss.
</h3>

<p align="center">
  <a href="./patches/qwen4-rtx5060-turbo.patch"><img src="https://img.shields.io/badge/CUDA-13.5%20%7C%20sm__120a-171717?style=flat&amp;labelColor=525252" alt="CUDA 13.5 sm_120a"></a>
  <a href="./docs/BENCHMARKS.md#1-gate-1--bit-exact-mathematical-fidelity"><img src="https://img.shields.io/badge/Mean%20KLD-0.000000-171717?style=flat&amp;labelColor=525252" alt="Mean KLD 0.000000"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-171717?style=flat&amp;labelColor=525252" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#live-comparison">Live Demos</a> |
  <a href="#getting-started">Getting Started</a> |
  <a href="./docs/BENCHMARKS.md">Benchmarks</a> |
  <a href="./docs/CONFIGURATION.md">Configuration</a> |
  <a href="./patches/qwen4-rtx5060-turbo.patch">Source Patch</a> |
  <a href="https://github.com/mendotaAI/qwen4-rtx5060-turbo/releases">Releases</a>
</p>

---

**Qwen4-35B-A3B** packs **57B total parameters** (a 35B 256-expert MoE backbone plus a 20.27 GiB external `Q8_0` Engram table). On a standard **8 GB gaming GPU + 15 GB RAM**, stock runtimes choke on `mmap` page-cache thrashing, 40-split CUDA graphs, and Windows WDDM VRAM spills.

**`qwen4-rtx5060-turbo`** is a drop-in [`llama.cpp`](https://github.com/ggml-org/llama.cpp) optimization recipe engineered specifically for constrained consumer GPUs: **2× faster at 32K–62K context, up to 129 tok/s on short code, 58% less host RAM (`4.39 GiB` at 62K), and 100% bit-exact (`Mean KLD = 0.000000`) output.**

## Live Comparison

Both recordings below were captured directly from real SSE streams on the **same RTX 5060 8 GB + 15.2 GB DDR5 desktop** (`temperature=0.0, seed=42`, no cherry-picking).

### 32K Codebase Context — `1.73×` Prefill · `1.85×` Decode · `-59.8%` Host RAM

<p align="center">
  <img src="./docs/assets/demo-32k.gif" alt="32K codebase context live streaming comparison: upstream llama.cpp vs qwen4-rtx5060-turbo" width="100%">
</p>

<details open>
<summary><b>Short-Context Code Generation (1.0× Real-Time) — 1.23× Faster · -52.9% Host RAM (4.50 vs 9.55 GiB)</b></summary>

<p align="center">
  <img src="./docs/assets/demo-short.gif" alt="Short coding 1.0x real-time streaming comparison: upstream llama.cpp vs qwen4-rtx5060-turbo" width="100%">
</p>

</details>

## Why Consumer GPUs Need This

- **Fits 8 GB VRAM + 15 GB RAM without thrashing** — **Direct-PLE** replaces `20.27 GiB` Engram `mmap` with an `8×QD32` `NO_BUFFERING` NVMe reader, `272 MiB` 8-way row cache, and parallel CPU dequantization (`-58.3%` 62K host RAM). **Auto-VRAM Guard** reads live free GPU memory and caps `--moe-cache-mib` safely below the Windows WDDM spill cliff (`±4 MiB` at 62K).
- **2× faster where stock runtimes stall** — **Zero-Split Super CUDA Graph** merges `29/41` layers (`blk.40 + L0..L27`, `6.83 GiB`) into one continuous graph via GPU-resident `slot_map_dev` and negative-slot PCIe Zero-Copy fallback. **CGOPipe** zero-copy Prefill DMA pushes 62K prefill to `778–1,101 tok/s` (outperforming 96 GB RAM engines), while Blackwell `sm_120a` 64-register 0-spill MoE kernels, `Q4_0`/`FP8` sparse KV FlashAttention with `K+V` deduplication, Direct-Slots, and 152K draft vocab cropping eliminate every remaining bottleneck.
- **Zero accuracy compromise — plus opt-in 4-bit precision** — Every default optimization is mathematically lossless (`Mean KLD = 0.000000`, `Same top-1 = 100.000%`), scoring **`80.81%` (`160/198`) on official `GPQA Diamond`** (`93.0%` of BF16). Need higher fidelity? Enable **HPMoE** to dynamically run hot experts in true 4-bit (`IQ4_XS`/`Q4_K`) inside the same 8 GB VRAM with **0 extra RAM** (`Max KLD -44.6%`, `1.86×` faster than pure 4-bit).

## Architecture

<p align="center">
  <img src="./docs/assets/architecture.svg" alt="qwen4-rtx5060-turbo three-tier heterogeneous architecture" width="100%">
</p>

## Performance

Measured on **RTX 5060 8 GB (`sm_120a`) + Ryzen 7 9800X3D + 15.19 GB DDR5 + PCIe 5.0 NVMe** (Windows 11, CUDA 13.5). All default modes are **100% bit-exact** (`Mean KLD = 0.000000`, `46,692 / 46,692` token match on `AA-Frontier-32`).

| Workload | Baseline | `qwen4-rtx5060-turbo` | Result |
| :--- | ---: | ---: | :--- |
| Short code peak (`DFlash2-Q8_0 n=5`) | `87.23 tok/s` | **`129.48 tok/s`** | `+48.4%` · `VRAM <= 7.6 GiB` |
| `AA-Frontier-32` end-to-end median | `57.46 tok/s` | **`86.96 tok/s`** | `+51.3%` · zero intelligence drop |
| 32K filled context decode (`FP8` / `Q4_0` KV) | `46.25 tok/s` | **`83.22 tok/s`** | `+79.9%` · sparse quantized KV FA |
| 62K filled context prefill (`62,002` tok) | `372.89 tok/s` (mmap PLE) | **`778.15 – 1,101 tok/s`** | `+108.7%` · beats 96 GB `PolyStrata` (`529`) |
| 62K filled context decode (`62,002` tok) | `41.11` cold / `47.72` warm | **`51.19` cold / `56.40 – 61.14` warm** | `+24.5%` cold · **`4.39 GiB` RSS (`-58.3%`)** |
| Official `GPQA Diamond` (full 198 items) | `86.90%` (BF16) | **`80.81% (160/198)`** @ `81.03 tok/s` | `92.99%` BF16 fidelity · `94.12%` non-truncated |

See [**Benchmarks & Verification**](./docs/BENCHMARKS.md) for incremental ablation progression, 62K head-to-head telemetry, HPMoE 4-bit scaling, and the **7 empirically rejected approaches**.

## Getting Started

> This repository distributes the optimization recipe, build scripts, and docs only — **no third-party model weights** are included.

### 1. Install the runtime

Download the prebuilt Windows x64 CUDA 13.5 archive from [GitHub Releases](https://github.com/mendotaAI/qwen4-rtx5060-turbo/releases) and extract `bin/` into the repository root, or build from source in one command:

```powershell
# Windows (VS 2022 + CUDA 12.8/13.5 + CMake + Ninja)
.\scripts\build_from_source.ps1 -CudaArch "120a" -Jobs 12
```

<details>
<summary>Linux / WSL2 source build &amp; GPU architecture targets</summary>

```bash
# Use 120a for RTX 50-series (Blackwell), 89 for RTX 40-series, 86 for RTX 30-series
./scripts/build_from_source.sh 120a 12
```

</details>

### 2. Download weights into `models/`

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --local-dir ./models/Qwen4-35B-A3B-GGUF
```

### 3. Launch (`http://127.0.0.1:8080`)

```powershell
# Default recipe: 64K context with auto Direct-PLE + CGOPipe + MTP n=2 + WDDM VRAM Guard
.\scripts\serve.ps1 -Mode moe-cache -Context 65536 -KvType q4_0
```

See [**Configuration & Build Reference**](./docs/CONFIGURATION.md) for optional `DFlash2` short-context turbo mode, `HPMoE` Hot-4bit mode, `GSQ-RCO` weights, and all runtime environment variables.

## Documentation

- [**Benchmarks & 3-Gate Verification**](./docs/BENCHMARKS.md) — ablation progression, 62K head-to-head, `GPQA Diamond 198`, and 7 rejected approaches
- [**Configuration & Build Reference**](./docs/CONFIGURATION.md) — model weights, `serve.ps1` flags, environment variables, and build options
- [**Patch Recipe**](./patches/qwen4-rtx5060-turbo.patch) — single unified diff against [`ggml-org/llama.cpp@4f96610`](./patches/BASE_COMMIT.txt)

## Contributing

Contributions and cross-GPU benchmark reports are welcome. Review [`CONTRIBUTING.md`](./CONTRIBUTING.md) for the 3-gate verification standard (`Mean KLD = 0.000000`, same-machine A/B telemetry, and deterministic reasoning check) before opening a pull request.

## Citation

```bibtex
@misc{qwen4_rtx5060_turbo_2026,
  title  = {qwen4-rtx5060-turbo: Bit-Exact Heterogeneous Inference for Qwen4-35B-A3B on 8 GB VRAM},
  author = {mendotaAI},
  year   = {2026},
  url    = {https://github.com/mendotaAI/qwen4-rtx5060-turbo}
}
```

## Acknowledgments & License

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`4f96610`), integrating or adapting upstream PRs `#33879`, `#33873`, `#33912`, `#33682` (`q8_0` base), `#34015`, and `#34046`. Architectural ideas were informed by **MoE-Lightning**, **KTransformers**, **Fiddler**, **PowerInfer**, **SGLang**, and **PolyStrata**. Model and draft weights belong to **Alibaba Qwen**, **Unsloth**, **ISTA-DASLab**, and **RadixArk**; this repository contributes inference engine engineering only and does not train or redistribute weights.

Licensed under the [MIT License](./LICENSE).
