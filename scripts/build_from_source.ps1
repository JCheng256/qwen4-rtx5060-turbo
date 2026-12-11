<#
.SYNOPSIS
    One-command Windows source build for qwen4-rtx5060-turbo (upstream llama.cpp + optimization patch).
.EXAMPLE
    .\scripts\build_from_source.ps1 -CudaArch "120a" -Jobs 12
#>
param(
    [string]$CudaArch = "120a",
    [int]$Jobs = 12,
    [string]$LlamaDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $LlamaDir) { $LlamaDir = Join-Path $RepoRoot "llama.cpp" }

$baseCommit = (Get-Content (Join-Path $RepoRoot "patches\BASE_COMMIT.txt") | Select-Object -First 1).Split(" ")[0].Trim()
$patchFile  = Join-Path $RepoRoot "patches\qwen4-rtx5060-turbo.patch"

if (-not (Test-Path $LlamaDir)) {
    Write-Host "[1/4] Cloning upstream ggml-org/llama.cpp..." -ForegroundColor Cyan
    git clone https://github.com/ggml-org/llama.cpp.git $LlamaDir
}

Push-Location $LlamaDir
try {
    Write-Host "[2/4] Checking out base commit $baseCommit and applying qwen4-rtx5060-turbo patch..." -ForegroundColor Cyan
    git checkout --force $baseCommit
    git apply --whitespace=nowarn $patchFile

    Write-Host "[3/4] Configuring CMake (CUDA arch=$CudaArch, FA all quants)..." -ForegroundColor Cyan
    cmake -B build -G Ninja `
        -DCMAKE_BUILD_TYPE=Release `
        -DGGML_CUDA=ON `
        -DCMAKE_CUDA_ARCHITECTURES="$CudaArch" `
        -DGGML_CUDA_FA_ALL_QUANTS=ON

    Write-Host "[4/4] Building llama-server, llama-perplexity, llama-cli..." -ForegroundColor Cyan
    cmake --build build --target llama-server llama-perplexity llama-cli -j $Jobs

    $binOut = Join-Path $RepoRoot "bin"
    New-Item -ItemType Directory -Force -Path $binOut | Out-Null
    Copy-Item -Force "build\bin\*" $binOut
    Write-Host "Build complete! Binaries copied to: $binOut" -ForegroundColor Green
} finally {
    Pop-Location
}
