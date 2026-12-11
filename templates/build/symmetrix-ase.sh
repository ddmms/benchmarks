#!/usr/bin/env bash
# Parameterized installer for Symmetrix Python/ASE bindings (CUDA + Kokkos)
#
# Usage:
#   ./symmetrix-ase.sh <machine-profile.env> [env_name] [symmetrix_repo_dir]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <machine-profile.env> [env_name] [symmetrix_repo_dir]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="$1"
ENV_NAME="${2:-symmetrix}"
SYMMETRIX_REPO="${3:-$PWD/symmetrix}"

# shellcheck disable=SC1090
source ~/.bashrc
# shellcheck disable=SC1090
source "$PROFILE"
load_build_env

export UV_LINK_MODE=copy
bash "$SCRIPT_DIR/janus-install.sh" "$ENV_NAME"

micromamba activate "$ENV_NAME"

if [[ ! -d "$SYMMETRIX_REPO" ]]; then
  git clone --recursive https://github.com/wcwitt/symmetrix "$SYMMETRIX_REPO"
fi

cd "$SYMMETRIX_REPO/symmetrix"

extra_settings=()
if [[ -n "${KOKKOS_CPU_ARCH_FLAG:-}" ]]; then
  extra_settings+=(--config-settings="cmake.define.${KOKKOS_CPU_ARCH_FLAG}=ON")
fi
if [[ -n "${CUDA_ARCH:-}" ]]; then
  extra_settings+=(--config-settings="cmake.define.CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
fi

uv pip install --verbose . \
  --config-settings=cmake.define.CMAKE_BUILD_TYPE=Release \
  --config-settings=cmake.define.CMAKE_CXX_COMPILER="g++" \
  --config-settings="cmake.define.CMAKE_CXX_FLAGS=${CXX_ARCH_FLAG} -ffast-math" \
  --config-settings=cmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
  --config-settings=cmake.define.Kokkos_ENABLE_SERIAL=ON \
  --config-settings=cmake.define.Kokkos_ENABLE_CUDA=ON \
  --config-settings="cmake.define.Kokkos_ARCH_NATIVE=${KOKKOS_ARCH_NATIVE}" \
  --config-settings=cmake.define.Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON \
  --config-settings=cmake.define.SYMMETRIX_KOKKOS=ON \
  --config-settings="cmake.define.${KOKKOS_GPU_ARCH}=ON" \
  --config-settings=cmake.define.CMAKE_CXX_SCAN_FOR_MODULES=OFF \
  --config-settings=cmake.define.SYMMETRIX_SPHERICART_CUDA=ON \
  "${extra_settings[@]}"
