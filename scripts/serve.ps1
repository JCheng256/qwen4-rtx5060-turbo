param(
    [ValidateSet("hybrid-ot", "moe-cache", "hybrid-cache", "entropy-pin", "all-cpu-exps", "long-ctx-128k")]
    [string]$Mode = "moe-cache",

    [string]$Model = "",
    [string]$Ple = "",
    [string]$DFlashModel = "",
    [string]$Hot4Model = "",
    [int]$Hot4MiB = 1792,
    [int]$Hot4Thr = 3,
    [int]$GpuMoELayers = 13,
    [int]$Ncmoe = 36,
    [int]$MoeCacheMiB = 0,
    [int]$Context = 12288,
    [int]$Parallel = 1,
    [int]$Threads = 12,
    [int]$DraftMax = 1,
    [ValidateSet("q8_0", "f8_e4m3", "q4_0", "f16")]
    [string]$KvType = "q8_0",
    [int]$WddmMarginMiB = 420,
    [switch]$NoAutoVram,
    [switch]$NoMtp,
    [switch]$NoThinking,
    [switch]$CodingSafe,
    [int]$Port = 8080
)

$RepoRoot = Split-Path -Parent $PSScriptRoot

if (-not $Model) {
    $candA = "$RepoRoot\models\Qwen4-35B-A3B-GGUF\UD-IQ2_XS\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    $candB = "$RepoRoot\models\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    $Model = if (Test-Path $candA) { $candA } else { $candB }
}

$server = @(
    "$RepoRoot\bin\llama-server.exe",
    "$RepoRoot\build\bin\llama-server.exe",
    "$RepoRoot\llama.cpp\build\bin\llama-server.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $server) {
    Write-Error "llama-server.exe not found. Extract the release zip into .\bin or run .\scripts\build_from_source.ps1"
    exit 1
}
if (-not (Test-Path $Model)) {
    Write-Error "Model file not found: $Model`nDownload UD-IQ2_XS and engram-Q8_0 from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF into .\models\"
    exit 1
}

# Auto-pick Q8_0 Engram if downloaded and -Ple not explicitly set
if (-not $Ple) {
    $q8Ple = @("$RepoRoot\models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file", "$RepoRoot\models\Qwen4-35B-A3B-engram-Q8_0.gguf_file") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($q8Ple -and (Test-Path $q8Ple)) {
        $Ple = $q8Ple
    }
}

if (-not $PSBoundParameters.ContainsKey("DraftMax") -and -not $DFlashModel -and -not $NoMtp -and $Context -ge 32768) {
    # 152K EN+CJK MTP vocab crop unlocks net-positive 2-token MTP drafting on long contexts (>=32K)
    $DraftMax = 2
}

# Auto WDDM VRAM Guard: query live free GPU VRAM and cap --moe-cache-mib safely below the Windows WDDM spill cliff
if (-not $NoAutoVram -and ($Mode -eq "moe-cache" -or $Mode -eq "hybrid-cache" -or $Mode -eq "entropy-pin")) {
    try {
        $smiLine = (& nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($smiLine) {
            $parts = $smiLine.Split(",") | ForEach-Object { [int]$_.Trim() }
            $vTotal = $parts[0]; $vUsed = $parts[1]; $vFree = $parts[2]
            # Empirical Qwen4-35B-A3B UD-IQ2_XS non-cache GPU footprint (MiB) at -np 1:
            #   base trunk (1895) + compute/1x DeltaNet RS (405) + 64 MiB per extra parallel slot
            #   + MTP blk.40 (~245 if enabled) + DFlash2 (~440 if enabled)
            #   + QSA 10-layer KV (~10.7 KiB/tok @ q8_0, ~10.0 @ fp8, ~5.8 @ q4_0, ~20.5 @ f16) + 250 MiB CUDA reserve
            $baseOverhead = 2550 + ([math]::Max(0, $Parallel - 1) * 64)
            if ($DFlashModel) {
                $baseOverhead += 440
            } elseif (-not $NoMtp) {
                $baseOverhead += 250
            }
            if ($Mode -eq "entropy-pin") {
                $baseOverhead += 960
            } elseif ($Mode -eq "hybrid-cache") {
                $baseOverhead += [int]((40 - $Ncmoe) * 240)
            }
            # Include QSA kpool + sparse FlashAttention F16 scratch (~2.5 KiB/tok) plus -b 2048 -ub 1024 prefill buffer at >=16K
            $kvBytesPerTok = if ($KvType -eq "f16") { 23552 } elseif ($KvType -eq "f8_e4m3") { 13312 } elseif ($KvType -eq "q4_0") { 8704 } else { 13824 }
            if ($Context -ge 16384) {
                $baseOverhead += 480
            }
            $kvMiB = [int]([math]::Ceiling(($Context * $kvBytesPerTok) / (1024.0 * 1024.0)))
            $safeCap = $vFree - $baseOverhead - $kvMiB - $WddmMarginMiB
            $safeCap = [int]([math]::Floor($safeCap / 64.0) * 64)
            if ($safeCap -lt 512) { $safeCap = 512 }
            if ($MoeCacheMiB -le 0) {
                $MoeCacheMiB = $safeCap
                Write-Host ("[Auto-VRAM Guard] GPU free={0} MiB (desktop used={1}/{2} MiB) | est non-cache={3} MiB (KV={4} MiB) -> auto --moe-cache-mib {5}" -f $vFree, $vUsed, $vTotal, ($baseOverhead + $kvMiB), $kvMiB, $MoeCacheMiB) -ForegroundColor Green
            } elseif ($MoeCacheMiB -gt $safeCap) {
                Write-Host ("[Auto-VRAM Guard] Clamping requested --moe-cache-mib {0} -> {1} MiB to prevent WDDM spill (GPU free={2} MiB, margin={3} MiB; pass -NoAutoVram to override)" -f $MoeCacheMiB, $safeCap, $vFree, $WddmMarginMiB) -ForegroundColor Yellow
                $MoeCacheMiB = $safeCap
            }
        }
    } catch {
        if ($MoeCacheMiB -le 0) { $MoeCacheMiB = 3072 }
    }
}
if ($MoeCacheMiB -le 0) { $MoeCacheMiB = 3072 }

$argsList = @(
    "--model", $Model,
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-ot", "per_layer_token_embd=CPU",
    "-fa", "on",
    "-ctk", $KvType,
    "-ctv", $KvType,
    "-np", "$Parallel",
    "-t", "$Threads",
    "--host", "127.0.0.1",
    "--port", "$Port"
)

if ($Ple) {
    $argsList += @("--ple", $Ple)
}

switch ($Mode) {
    "moe-cache" {
        $argsList += @("--fit", "off", "-ngl", "99", "-cmoe", "--moe-cache-mib", "$MoeCacheMiB", "-c", "$Context")
        if ($Context -ge 16384) {
            $argsList += @("-b", "2048", "-ub", "1024")
        }
    }
    "hybrid-cache" {
        # Keep first Ncmoe layers' MoE in CPU with dynamic GPU cache, and remaining (40-Ncmoe) layers statically on GPU.
        $argsList += @("-ngl", "99", "-ncmoe", "$Ncmoe", "--moe-cache-mib", "$MoeCacheMiB", "-c", "$Context")
    }
    "entropy-pin" {
        # High-entropy 32K profile: statically pin top-4 highest-entropy layers (0, 2, 14, 18) + blk.40 (MTP) on GPU,
        # and let --moe-cache-mib dynamically cache the remaining 36 skewed layers (53.54 tok/s @ 32K, 7,507 MiB VRAM).
        $pinSet = @(0, 2, 14, 18)
        $upper = if ($DFlashModel) { 40 } else { 39 }
        $cpuLayers = (0..$upper | Where-Object { $pinSet -notcontains $_ }) -join "|"
        $argsList += @("-ngl", "99", "-ot", "blk\.($cpuLayers)\.ffn_.*_exps\.=CPU", "--moe-cache-mib", "$MoeCacheMiB", "-c", "$Context")
    }
    "hybrid-ot" {
        # Keep non-expert layers + first N routed MoE layers + blk.40 (MTP when enabled) on GPU.
        $upper = if ($DFlashModel) { 40 } else { 39 }
        $cpuLayers = ($GpuMoELayers..$upper) -join "|"
        $argsList += @("-ngl", "99", "-ot", "blk\.($cpuLayers)\.ffn_.*_exps\.=CPU", "-c", "$Context")
    }
    "all-cpu-exps" {
        $argsList += @("-ngl", "99", "-ot", "\.ffn_.*_exps\.=CPU", "-c", "$Context")
    }
    "long-ctx-128k" {
        $cpuLayers = ($GpuMoELayers..40) -join "|"
        $argsList += @("-ngl", "99", "-ot", "blk\.($cpuLayers)\.ffn_.*_exps\.=CPU", "-c", "131072", "-b", "2048", "-ub", "512")
    }
}

if ($DFlashModel) {
    $argsList += @("--spec-type", "draft-dflash2", "-md", $DFlashModel, "-ngld", "99", "--spec-draft-n-max", "$DraftMax")
} elseif (-not $NoMtp) {
    $argsList += @("--spec-type", "draft-mtp", "--spec-draft-n-max", "$DraftMax")
}

if ($CodingSafe) {
    # Track 3 proven 2-bit coding profile: 17/18 (94.4%) pass rate, eliminates repetition loops.
    $argsList += @("--reasoning", "off", "--temp", "0.0", "--presence-penalty", "1.5")
} elseif ($NoThinking) {
    $argsList += @("--reasoning", "off", "--temp", "0.7", "--top-p", "0.80", "--top-k", "20", "--min-p", "0.01", "--presence-penalty", "1.5")
} else {
    $argsList += @("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.01", "--presence-penalty", "1.5")
}

if ($Hot4Model) {
    if (-not (Test-Path $Hot4Model)) {
        Write-Error "Hot4 donor GGUF not found: $Hot4Model"
        exit 1
    }
    $env:LLAMA_MOE_HOT4_PATH = $Hot4Model
    $env:LLAMA_MOE_HOT4_MIB  = "$Hot4MiB"
    $env:LLAMA_MOE_HOT4_THR  = "$Hot4Thr"
    Write-Host ("[HPMoE] Enabled Dynamic Hot-4bit + Cold-2bit Cache: donor={0} | hot4={1} MiB | thr={2}" -f (Split-Path $Hot4Model -Leaf), $Hot4MiB, $Hot4Thr) -ForegroundColor Magenta
} else {
    Remove-Item Env:LLAMA_MOE_HOT4_PATH -ErrorAction SilentlyContinue
}

Write-Host "Launching llama-server ($Mode):" -ForegroundColor Cyan
Write-Host ("  " + $server + " " + ($argsList -join " "))
& $server @argsList
