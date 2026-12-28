#!/usr/bin/env bash
# Zero-Python pure-Rust bootstrap for Google Colab / Modal / Linux GPUs (NVIDIA CUDA or AMD ROCm).
# Usage:
#   bash kora_rs_hip/colab_bootstrap.sh            # install rustc (if missing), build release, run probe + audit-all
#   bash kora_rs_hip/colab_bootstrap.sh bench-m1   # run Milestone 1 GEMM + RMSNorm + CUDA/HIP Graph benchmark
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== 1. GPU Hardware Check ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
elif command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname
else
  echo "Warning: neither nvidia-smi nor rocm-smi found in PATH."
fi

echo "=== 2. Rust 2024 Toolchain Check ==="
if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing minimal Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

echo "=== 3. Zero-Dependency Release Build (~10s) ==="
cargo test --release --locked --quiet
cargo build --release --locked

BIN="./target/release/kora-rs-hip"
echo "=== 4. Auto-Detect Probe & Live Parity Gate ==="
"$BIN" probe
if [ "${1:-audit}" = "bench-m1" ]; then
  "$BIN" bench-m1
else
  "$BIN" audit-all
fi

echo "=== READY: $BIN passed all live GPU gates ==="
