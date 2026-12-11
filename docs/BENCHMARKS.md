# Benchmarks & 3-Gate Verification

All measurements were collected on the same reference desktop unless explicitly labeled as external reference:

* **GPU**: NVIDIA GeForce RTX 5060 8 GB (Blackwell `sm_120a`, 30 SMs, 24 MiB L2, GDDR7)
* **CPU**: AMD Ryzen 7 9800X3D (8C/16T Zen 5, 96 MB 3D V-Cache, AVX-512 VNNI)
* **RAM / Storage**: 15.19 GB DDR5 · ZHITAI TiPlus9100 2 TB PCIe 5.0 NVMe
* **OS / Toolchain**: Windows 11 x64 · MSVC 14.44 · CUDA 13.5

---

## 1. Gate 1 — Bit-Exact Mathematical Fidelity

Verified with `llama-perplexity --kl-divergence` (`-c 512`, `chunks=3`, `-cmoe --moe-cache-mib 1536`) comparing **v1.0.0 (Direct-PLE + CGOPipe + QSA Dedup)** against the **pre-Direct-PLE Blackwell kernel baseline**:

| Metric | Pre-Direct-PLE Baseline | `v1.0.0` Full Stack | Delta / Status |
| :--- | ---: | ---: | :--- |
| `Mean PPL` | `3.183579 ± 0.240822` | `3.183585 ± 0.240822` | `1.000002×` |
| **`Mean KLD`** | Reference | **`0.000000 ± 0.000000`** | **Pass (Bit-Exact)** |
| **`Maximum KLD`** | Reference | **`0.000046`** | **Pass (`< 0.0001`)** |
| **`Same top-1`** | Reference | **`100.000 ± 0.000 %`** | **Pass** |
| Short `MTP1` deterministic match (`512` tok) | Reference | `512 / 512` | **100% Exact** |
| Short `DFlash2 n=5` deterministic match (`512` tok) | Reference | `512 / 512` | **100% Exact** |
| 62K `MTP2` deterministic match (`384` tok) | Reference | `384 / 384` | **100% Exact** |

---

## 2. Gate 2 — Same-Machine Throughput, VRAM & Host RSS

### 2.1 62,002-Token Context-Filled Head-to-Head (`15.2 GB` vs `96 GB` RAM)

Back-to-back evaluation on identical `62,002`-token diverse technical prompts (`--moe-cache-mib 2624`, `-ctk q4_0 -ctv q4_0`):

| Engine | Host RAM | 62K Prefill | 62K Cold Decode | 62K Warm Decode | Peak VRAM | Process RSS | Lossless? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pre-Direct-PLE (`mmap` PLE)** | `15.2 GB` | `372.89 tok/s` | `41.11 tok/s` | `47.72 tok/s` | `7,103 MiB` | `10,529.2 MiB` | Yes |
| **`qwen4-rtx5060-turbo` v1.0.0** | **`15.2 GB`** | **`778.15 tok/s` (`+108.7%`)** | **`51.19 tok/s` (`+24.5%`)** | **`56.40 tok/s` (`+18.2%`)** | **`7,426 MiB`** | **`4,394.8 MiB` (`-58.3%`)** | **Yes** |
| *v1.0.0 Peak (structured / warm `q8_0`)* | *`15.2 GB`* | *`1,101.00 tok/s`* | *`54.64 tok/s`* | *`60.60 – 61.14 tok/s`* | *`<= 7,430 MiB`* | *`4,378 MiB`* | *Yes* |
| *External Reference: `PolyStrata`* | *`96.0 GB`* | *`529.00 tok/s`* | *—* | *`78.20 tok/s`* | *`~7,800 MiB`* | *`> 32 GiB` resident* | *No (`--tail-skip 4`)* |

### 2.2 Short-Context & HPMoE Regression Check

| Workload | Pre-Direct-PLE Baseline | `v1.0.0` Full Stack | Host RSS Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Short `MTP1` (`mc=2944`) | `52.23` (peak `55.02`) t/s | `52.10` (peak `54.68`) t/s | `7,001 → 5,380 MiB` (`-23.2%`) | 100% token-identical |
| Short `DFlash2 n=5` (`mc=2688`) | `76.90` (peak `77.71`) t/s | `75.88` (peak **`78.89`**) t/s | `8,023 → 7,138 MiB` (`-11.0%`) | 100% token-identical |
| Short `HPMoE + DFlash2 n=5` (warm) | `61.22` (peak `65.97`) t/s | **`63.40` (peak `70.46`) t/s** | `6,586 → 4,816 MiB` (`-26.9%`) | Auto NVMe queue yield (`+6.8%` peak) |

### 2.3 Incremental Optimization Progression

| Milestone | Short Code Peak | 32K Decode | 62K Prefill | 62K Decode | `AA-Frontier-32` Median | Peak VRAM | Key Optimization |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Upstream `b13019` Baseline** | `87.23 t/s` | `46.25 t/s` | ~`340 t/s` | `37.78 t/s` | `57.46 t/s` | `~7,700 MiB` | Stock `llama-moe-cache` |
| **CUDA Fusions + PD Separation** | `95.20 t/s` | `55.70 t/s` | ~`550 t/s` | `43.42 t/s` | `69.44 t/s` | `7,432 MiB` | 6 Qwen4 CUDA fusions, PD separation, adaptive prefetch |
| **Community Speculative & KV PRs** | `112.17 t/s` | `63.14 t/s` | ~`600 t/s` | `48.00 t/s` | `80.51 t/s` | `7,608 MiB` | Upstream PRs `#33879`, `#33873`, `#33912` |
| **Sparse KV + Direct-Slots + Crop** | `116+ t/s` | `71.68 t/s` | ~`600 t/s` | `52.25 t/s` | `79.92 t/s` | `7,647 MiB` | `Q4_0/FP8` sparse KV FA, Direct-Slots, 152K DFlash2 crop |
| **Super CUDA Graph + `sm_120a`** | **`129.48 t/s`** | `80.69 t/s` | ~`580 t/s` | `61.14 t/s` | **`86.96 t/s`** | `7,599 MiB` | Zero-Split Super-Graph, TMA/GDN streaming, `-np 1`, `GSQ-RCO` |
| **HPMoE Hot-4bit (Opt-in)** | — | — | — | — | `73.44 t/s` (`1.86×` pure 4b) | `7,510 MiB` | Dynamic Hot-4bit + Cold-2bit (`PPL 3.022`, `Max KLD -44.6%`) |
| **Blackwell Register & Vector Kernels** | `+4.5%–8.9%` | **`83.22 t/s`** | `372.89 t/s` | `41.11 / 47.72 t/s` | `86.47 t/s` HPMoE peak | `0 MiB` delta | 64-reg MoE (0 spill), `Q6K_K256`, `HC vec4`, GDN 3-in-1 |
| **`v1.0.0` Direct-PLE + CGOPipe** | **`129.48 t/s`** | **`83.22 t/s`** | **`778.15 – 1,101 t/s`** | **`51.19 / 56.40 – 61.14 t/s`** | **46,692/46,692 exact** | **`7,426 MiB`** | `Direct-PLE`, 29L Super-Graph, `CGOPipe`, MTP2 crop, QSA dedup |

---

## 3. Gate 3 — Deterministic Intelligence & External Benchmarks

### 3.1 Frozen `AA-Frontier-32` (4-Pillar Deterministic Suite)

| Profile | Overall | Math | Coding | Science | Agentic | Median Speed | 6-Chunk PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline `b13019`** (`UD-IQ2_XS`) | `38.33%` | `25.0%` | `25.0%` | `50.0%` | `53.3%` | `57.46 t/s` | `3.0981` |
| **Balanced (`UD-IQ2_XS`, `deep4k`)** | **`51.09%`** | `25.0%` | **`50.0%`** | **`75.0%`** | `54.4%` | `86.61 t/s` | `3.0981` |
| **Agent / Science (`GSQ-RCO IQ2_S`)** | `50.83%` | `25.0%` | `37.5%` | **`75.0%`** (`SciCode 6/6`) | **`65.8%`** | **`86.96 t/s`** | `3.2137` |
| **HPMoE Hot-4bit (`1792 MiB`)** | `47.19%` | `25.0%` | `37.5%` | `62.5%` | **`63.8%`** | `73.44 t/s` | **`3.0220`** |
| **`v1.0.0` Verification (`rb1024`)** | `44.06%` | `25.0%` | `50.0%` | `50.0%` | `51.25%` | `80.94 t/s` | `46,692/46,692` exact |

### 3.2 External Official `GPQA Diamond` (Full 198 Items)

* **Configuration**: `UD-IQ2_XS` + `Q8_0` Engram + `DFlash2-Q8_0 (n=3)`, `reasoning_budget=3072`, `max_tokens=4096`, `temperature=0.0`.
* **Score**: **`160 / 198 (80.81%)`** — Physics **`89.53%`** (`77/86`), Biology **`84.21%`** (`16/19`), Chemistry **`72.04%`** (`67/93`), `0` extraction failures.
* **Throughput & Fidelity**: **`81.03 tok/s`** median (`99.1 tok/s` peak, `395,407` tokens total); **`92.99%` fidelity** relative to official BF16 (`86.90%`), and **`94.12%`** accuracy on the 119 items that completed within the 3K thinking budget.

---

## 4. 7 Empirically Rejected Approaches

Every optimization below was implemented, profiled, and reverted after failing one or more of the 3 hard gates:

| Rejected Approach | Measured Evidence | Root Cause & Engineering Decision |
| :--- | :--- | :--- |
| **SVD Low-Rank Expert Compression** | Single-expert `r_eff = 75%–85%` full rank; cross-256-expert cosine mean `0.39%` (`r_eff = 250–256/256`) | Routed experts are mathematically orthogonal and incompressible — discarded. |
| **Cross-Origin GGUF Grafting (`Graft-v1`)** | Lowest PPL (`3.0750`), but `AA-Frontier-32` collapsed `51.09% → 38.86%` (Coding `4/8 → 1/8`) | Mismatched quantization residual compensation across labs — deleted. |
| **GDN `BF16` / `F16` Recurrent State** | `Max KLD` rose to `0.457 / 0.124`; `DFlash2` accept rate dropped `-8.0%` to `-17.7%` | At `-np 1`, F32 recurrent state is only `60 MiB` — reverted to F32. |
| **Static Offline Hot-Expert Pinning** | Single-domain Top-32 covered `73.6%`, collapsing to **`19.4%`** cross-domain (`EN+Math → ZH+Code`) | Invalidated static pinning; motivated dynamic online **HPMoE**. |
| **Local 2-bit `StepCritic` Rollback** | `0.8927` AUROC caught `3/3` failures, but same-model retry recovery was **`0/3`** (`-14%` speed) | 2-bit knowledge blind spots cannot self-heal via resampling — reverted. |
| **5 Non-Bit-Exact Custom Kernels** | Small `KLD 0.027–0.091` flipped 2-bit MoE top-8 routing (`AA-Frontier-32`: `51.1% → 34.7%`) | Reverted all 5; locked strict `Mean KLD = 0.000000` gate. |
| **Sync CPU Co-Exec on 15.2 GB RAM** | 98.9% `0 ULP` exact vs GPU, but unpinned tail `L28..39` page faults stalled `moe_down` (`52.0 → 34.9 t/s`) | Defaulted `LLAMA_MOE_CPU_COEXEC=0`; retained as opt-in for `>=32 GB` RAM hosts. |
