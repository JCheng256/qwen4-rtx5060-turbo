#!/usr/bin/env bash
# One-command Linux CUDA source build for qwen4-rtx5060-turbo
# Usage: ./scripts/build_from_source.sh [CUDA_ARCH=120a] [JOBS=12]
set -euo pipefail

CUDA_ARCH="${1:-120a}"
JOBS="${2:-12}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${REPO_ROOT}/llama.cpp"
BASE_COMMIT="$(head -n 1 "${REPO_ROOT}/patches/BASE_COMMIT.txt" | awk '{print $1}')"
PATCH_FILE="${REPO_ROOT}/patches/qwen4-rtx5060-turbo.patch"

if [ ! -d "${LLAMA_DIR}" ]; then
  echo "[1/4] Cloning upstream ggml-org/llama.cpp..."
  git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

cd "${LLAMA_DIR}"
echo "[2/4] Checking out ${BASE_COMMIT} and applying qwen4-rtx5060-turbo patch..."
git checkout --force "${BASE_COMMIT}"
git apply --whitespace=nowarn "${PATCH_FILE}"

echo "[3/4] Configuring CMake (CUDA_ARCH=${CUDA_ARCH})..."
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DGGML_CUDA_FA_ALL_QUANTS=ON

echo "[4/4] Building llama-server, llama-perplexity, llama-cli..."
cmake --build build --target llama-server llama-perplexity llama-cli -j "${JOBS}"

mkdir -p "${REPO_ROOT}/bin"
cp -f build/bin/* "${REPO_ROOT}/bin/"
echo "Done! Binaries copied to ${REPO_ROOT}/bin"
