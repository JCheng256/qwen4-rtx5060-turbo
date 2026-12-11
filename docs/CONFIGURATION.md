# Configuration, Weights & Build Reference

## 1. Supported Model Weights

`qwen4-rtx5060-turbo` does **not** redistribute third-party weights. All profiles share a single `Q8_0` external Engram table and support switching between `UD-IQ2_XS` and `GSQ-RCO IQ2_S` without duplicating Engram storage.

| Weight File | Publisher | Size | Role |
| :--- | :--- | ---: | :--- |
| `Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `12.06 GiB` | Default balanced 2-bit backbone (`51.09%` AA-Frontier / `80.81%` GPQA) |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `20.27 GiB` | Shared external Engram table (streamed via `Direct-PLE`, `0` mmap) |
| `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` | [RadixArk](https://huggingface.co/RadixArk) | `0.40 GiB` | Parallel block speculative drafter (`~85%` accept, up to `129.48 tok/s`) |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` *(Optional)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) | `12.47 GiB` | Agent/Science backbone (`SciCode 6/6`, `Agentic 65.83%`, `86.96 tok/s`) |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` *(Optional)* | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `19.11 GiB` | Optional 0-RAM lazy NVMe donor for **HPMoE** Hot-4bit mode |

### Downloading Weights

```bash
# Default balanced weights: UD-IQ2_XS (12.06 GiB) + Q8_0 Engram (20.27 GiB)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --local-dir ./models/Qwen4-35B-A3B-GGUF
```

---

## 2. Launching (`scripts/serve.ps1`)

`scripts/serve.ps1` includes the **Auto-VRAM Guard**, which reads live `nvidia-smi` free memory at startup and computes the maximum safe `--moe-cache-mib` below the Windows WDDM spill cliff (`<= 7,520 MiB`).

| Mode | Command | Target Workload |
| :--- | :--- | :--- |
| **64K Long-Context (Default)** | `.\scripts\serve.ps1 -Mode moe-cache -Context 65536 -KvType q4_0` | 64K RAG & codebase analysis (`778+ t/s` prefill, `4.39 GiB` RSS, auto `MTP n=2`) |
| **Short-Context Turbo** | `.\scripts\serve.ps1 -Mode moe-cache -Context 16384 -DraftMax 3 -KvType q4_0 -DFlashModel .\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf` | Everyday coding & chat (`86–129 tok/s`) |
| **Agent / Science (`GSQ-RCO`)** | `.\scripts\serve.ps1 -Model .\models\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf -Context 16384 -DraftMax 3 -KvType q4_0 -DFlashModel .\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf` | Tool-calling agents & scientific computation (`SciCode 6/6`, `Agentic 65.83%`) |
| **HPMoE Hot-4bit (Opt-in)** | `.\scripts\serve.ps1 -Context 16384 -DraftMax 3 -KvType q4_0 -DFlashModel .\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf -Hot4Model .\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Hot4MiB 1792` | High-fidelity 4-bit hot experts at `0` extra VRAM/RAM (`PPL 3.022`, `Max KLD -44.6%`) |

### Useful `serve.ps1` Flags

* `-CodingSafe`: sets `--reasoning off --temp 0.0 --presence-penalty 1.5` (eliminates 2-bit repetition loops; `17/18` coding probe pass rate).
* `-NoThinking`: disables thinking tokens for low-latency chat.
* `-WddmMarginMiB <int>`: adjusts safety margin below Windows WDDM spill threshold (default `420`).
* `-NoAutoVram`: disables Auto-VRAM Guard when manually tuning `--moe-cache-mib`.

---

## 3. Runtime Environment Variables

| Variable | Default | Scope & Behavior |
| :--- | :---: | :--- |
| `LLAMA_PLE_DIRECT` | `auto` | `auto` enables Direct-PLE on `< 38 GiB` RAM hosts and automatically yields NVMe queue when HPMoE is active; set `1` or `0` to force. |
| `LLAMA_PLE_DIRECT_MIB` | `288` | Direct-PLE 8-way set-associative row cache budget (rounds down to power-of-2 sets, yielding `272 MiB`). |
| `LLAMA_MOE_SUPERGRAPH` | `auto` | RO-pinned Super-Graph memory budget in MiB (`0` disables; auto pins `29/41` layers on 15.2 GB RAM, all `41` layers on `>= 32 GB` RAM). |
| `LLAMA_MOE_SG_ORDER` | `head` | Pinning order after `blk.40`: `head` (`L0..L27`) or `tail` (`L39..L12`). |
| `QWEN4_MTP_VOCAB_LIMIT` | `152064` | Embedded `graph_mtp` EN+CJK vocab view crop (`0` disables; `-38.8%` Q6_K LM-head bandwidth, 100% lossless via full-vocab verification). |
| `LLAMA_MOE_HOT4_PATH` | *(unset)* | Path to same-family 4-bit GGUF donor (`UD-IQ4_XS`) to activate HPMoE dynamic Hot-4bit mode. |
| `LLAMA_MOE_HOT4_MIB` | `1792` | VRAM budget carved inside `--moe-cache-mib` for Hot-4bit experts (`0` net VRAM increase). |
| `LLAMA_MOE_HOT4_THR` | `3` | Hit threshold before async background NVMe promotion to Hot-4bit bank. |
| `GGML_CUDA_Q8_SHARE` | `1` | Stream-level `Q8_1` activation cache shared across sibling `MMVQ` ops (`0` disables). |
| `GGML_CUDA_SPARSE_MASK_V8` | `1` | 128-bit `uint4` sparse attention mask compaction with empty-chunk skip (`0` disables). |
| `GGML_CUDA_KV_PAIR_DEDUP` | `1` | Sorted-list binary-search deduplication + fused `K+V` sparse row dequantizer (`0` disables). |
| `LLAMA_MOE_CPU_COEXEC` | `0` | Opt-in 0-ULP AVX2 CPU cold-expert co-executor (`1..4` coldest misses/layer; recommended only on `>= 32 GB` RAM hosts where weights do not page-fault). |

---

## 4. Building From Source

### Requirements
* **Windows**: Visual Studio 2022 (MSVC 14.44+), Windows 10/11 SDK, CUDA Toolkit 12.8 or 13.5, CMake, Ninja, Git.
* **Linux**: GCC/Clang with C++17, CUDA Toolkit 12.8+, CMake, Ninja, Git.

### GPU Architecture Targets (`-CudaArch`)
* **RTX 50-series (Blackwell)**: `120a` *(enables TMA `cp.async.bulk`, `L1::no_allocate` streaming, and 64-reg occupancy tuning)*
* **RTX 40-series (Ada Lovelace)**: `89`
* **RTX 30-series (Ampere)**: `86`

```powershell
# Windows
.\scripts\build_from_source.ps1 -CudaArch "120a" -Jobs 12
```

```bash
# Linux
./scripts/build_from_source.sh 120a 12
```

---

## 5. Verifying Bit-Exactness (`llama-perplexity`)

```powershell
# Generate reference logits with a baseline binary, then compare KLD on any text corpus:
.\bin\llama-perplexity.exe -m .\models\Qwen4-35B-A3B-GGUF\UD-IQ2_XS\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf `
  --ple .\models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file -f corpus.txt `
  -c 512 --chunks 3 -ngl 99 -cmoe --fit off --moe-cache-mib 1536 --kl-divergence-base base.bin --kl-divergence
```
