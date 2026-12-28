#!/usr/bin/env bash
# Usage: bash colab_bootstrap.sh [probe|bench|audit]
# Always probe first. The default also runs audit-all. Use bench for bench-m1.
set -euo pipefail

mode=${1-audit}
case "$#:$mode" in
  0:audit|1:probe|1:bench|1:audit) ;;
  *) echo "Usage: $0 [probe|bench|audit]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v cc >/dev/null; then
  if ! command -v gcc >/dev/null; then
    echo "Missing C linker (cc or gcc). Install build-essential on Debian/Ubuntu." >&2
    exit 1
  fi
  export RUSTFLAGS="${RUSTFLAGS:-} -C linker=gcc"
fi
if ! command -v curl >/dev/null; then
  echo "Missing curl. Install curl and ca-certificates before running this script." >&2
  exit 1
fi

check_cuda_libraries() {
  local -a dirs roots sites
  local root site name file found resolved
  IFS=: read -r -a dirs <<< "${LD_LIBRARY_PATH:-}"
  roots=("${KORA_CUDA_LIB_DIR:-}" "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda)
  for root in "${roots[@]}"; do
    [[ -n "$root" ]] || continue
    dirs+=("$root" "$root/lib64" "$root/lib" "$root/targets/x86_64-linux/lib")
  done
  dirs+=(/usr/lib/x86_64-linux-gnu /usr/lib64 /lib/x86_64-linux-gnu
         /usr/local/nvidia/lib64 /usr/local/nvidia/lib /usr/lib/wsl/lib)
  IFS=: read -r -a sites <<< "${PYTHONPATH:-}"
  for root in /usr/local /usr /opt/conda "$HOME/.local" "${VIRTUAL_ENV:-}" "${CONDA_PREFIX:-}"; do
    [[ -n "$root" ]] || continue
    sites+=("$root"/lib/python3*/{site,dist}-packages)
  done
  for site in "${sites[@]}"; do
    [[ -d "$site" ]] || continue
    dirs+=("$site"/nvidia/{cuda_nvrtc,cublas,cu13}/lib)
  done
  for name in libcuda.so.1 libnvrtc.so libcublas.so; do
    found=
    for root in "${dirs[@]}"; do
      [[ -d "$root" && "$root" != */stubs* ]] || continue
      for file in "$root/$name" "$root/$name".*; do
        [[ -f "$file" ]] || continue
        [[ "$name" != libcuda.so.1 || "$file" == "$root/$name" ]] || continue
        resolved=$(readlink -f "$file" 2>/dev/null || echo "$file")
        [[ "$resolved" != */stubs* ]] || continue
        found=$file
        break 2
      done
    done
    if [[ -n "$found" ]]; then
      echo "  $name -> $found"
    elif [[ "$name" == libcuda.so.1 ]]; then
      echo "Warning: $name missing from search paths. Enable NVIDIA driver passthrough in the container." >&2
    else
      echo "Warning: $name missing. Minimal Modal/Docker images need CUDA Toolkit (NVRTC and cuBLAS) or NVIDIA wheels on the library path." >&2
    fi
  done
}

echo "=== 1. GPU hardware and libraries ==="
if command -v nvidia-smi >/dev/null || [[ -e /dev/nvidiactl || -d /proc/driver/nvidia || ${KORA_GPU_BACKEND:-} == cuda ]]; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || true
  check_cuda_libraries
elif command -v rocm-smi >/dev/null; then
  rocm-smi --showproductname || true
elif command -v rocminfo >/dev/null; then
  rocminfo | grep -E 'Marketing Name|Name: +gfx' || true
else
  echo "Warning: no NVIDIA or AMD hardware reporting tools found in PATH." >&2
fi

echo "=== 2. Rust toolchain (1.88+) ==="
rust_ready() {
  local version
  command -v cargo >/dev/null || return 1
  version=$(rustc --version 2>/dev/null) || return 1
  [[ "$version" =~ ^rustc[[:space:]]+([0-9]+)\.([0-9]+)\. ]] || return 1
  (( BASH_REMATCH[1] > 1 || (BASH_REMATCH[1] == 1 && BASH_REMATCH[2] >= 88) ))
}
if ! rust_ready; then
  export PATH="$HOME/.cargo/bin:$PATH"
  export RUSTUP_TOOLCHAIN=stable
  if command -v rustup >/dev/null; then
    rustup update stable
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  fi
  hash -r
  rust_ready || { echo "Rust 1.88+ and Cargo are required. Check rustup and PATH." >&2; exit 1; }
fi
rustc --version
cargo --version

echo "=== 3. Release tests and build ==="
cargo test --release --locked --quiet
cargo build --release --locked

BIN="${CARGO_TARGET_DIR:-./target}/release/kora-rs-hip"
echo "=== 4. Running $mode ==="
"$BIN" probe
case "$mode" in
  probe) completed=probe ;;
  bench) "$BIN" bench-m1; completed="probe + bench-m1" ;;
  audit) "$BIN" audit-all; completed="probe + audit-all" ;;
esac
echo "=== READY: $BIN passed $completed ==="
