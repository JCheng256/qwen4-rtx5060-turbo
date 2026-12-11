# Contributing to `qwen4-rtx5060-turbo`

Every kernel, memory-management, or scheduling PR in this repository follows a strict **3-Gate Verification Discipline** so speedups never silently degrade reasoning quality or trigger Windows WDDM VRAM spills.

## The 3 Hard Gates

1. **Gate 1 — Mathematical / Bit-Exact Fidelity**
   - Default-enabled optimizations **must** achieve `Mean KLD = 0.000000`, `Max KLD < 0.0001`, and `Same top-1 = 100.000%` via `llama-perplexity --kl-divergence` against the previous release binary, plus 100% token-for-token deterministic match (`temperature=0, seed=42`).
   - Any opt-in precision-changing feature (such as HPMoE dynamic 4-bit promotion) must prove **bit-exact zero regression** when disabled.

2. **Gate 2 — Same-Machine A/B Throughput & Memory Telemetry**
   - Measure `prefill`, `decode` (cold & warm), peak `nvidia-smi` VRAM (`<= 7,520 MiB` zero-WDDM-spill ceiling on 8 GB Windows GPUs), and host RSS back-to-back on the same machine.
   - Include regressions honestly; any feature that slows down the target hardware must be reverted or left opt-in (`default = 0`).

3. **Gate 3 — Deterministic Reasoning Regression Check**
   - Verify zero intelligence regression on deterministic multi-domain reasoning benchmarks (Math, Coding execution, Science, and multi-turn tool calling). Silent intelligence drops are not tolerated.

## Patch Workflow

All engine modifications are maintained as a clean unified diff against upstream `ggml-org/llama.cpp` (`patches/BASE_COMMIT.txt`):

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout $(head -n1 ../patches/BASE_COMMIT.txt | awk '{print $1}')
git apply ../patches/qwen4-rtx5060-turbo.patch
```

When submitting a PR, please attach:
- Updated patch or targeted diff,
- Gate 1 KLD output,
- Gate 2 before/after table with hardware specs (`GPU`, `VRAM`, `RAM`, `CUDA`, `OS`).
