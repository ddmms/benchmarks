#!/usr/bin/env bash
# Parameterized build script for LAMMPS + Kokkos + Symmetrix (CUDA GPU)
#
# Usage:
#   ./build-symmetrix-gpu.sh <machine-profile.env> [jobs]
# Example:
#   ./build-symmetrix-gpu.sh templates/machines/mary-coombs.env 16
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <machine-profile.env> [jobs]" >&2
  exit 1
fi

PROFILE="$1"
JOBS="${2:-$(nproc)}"

# shellcheck disable=SC1090
source "$PROFILE"
load_build_env

BASE_DIR="${BASE_DIR:-$PWD}"
LAMMPS_DIR="${LAMMPS_DIR:-$BASE_DIR/lammps}"
BUILD_DIR="${BUILD_DIR:-$BASE_DIR/build-symmetrix-gpu}"
INSTALL_DIR="${INSTALL_DIR:-${LMP_DIR:-$BASE_DIR/lammps-symmetrix-gpu}}"
if [[ "$INSTALL_DIR" != /* ]]; then
  INSTALL_DIR="$PWD/$INSTALL_DIR"
fi
SYMMETRIX_DIR="${SYMMETRIX_DIR:-$BASE_DIR/symmetrix}"
LAMMPS_BRANCH="${LAMMPS_BRANCH:-develop}"

if [[ ! -d "$LAMMPS_DIR" ]]; then
  git clone -b "$LAMMPS_BRANCH" https://github.com/lammps/lammps "$LAMMPS_DIR"
fi

if [[ ! -d "$SYMMETRIX_DIR" ]]; then
  git clone --recursive https://github.com/wcwitt/symmetrix "$SYMMETRIX_DIR"
fi

pushd "$SYMMETRIX_DIR/pair_symmetrix"
./install.sh "$LAMMPS_DIR"
popd

rm -rf "$BUILD_DIR" "$INSTALL_DIR"

cmake_extra=()
if [[ -n "${CUDA_ARCH:-}" ]]; then
  cmake_extra+=(-D "CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
fi
if [[ -n "${KOKKOS_CPU_ARCH_FLAG:-}" ]]; then
  cmake_extra+=(-D "${KOKKOS_CPU_ARCH_FLAG}=ON")
fi

cmake \
  -B "$BUILD_DIR" -G Ninja \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CXX_STANDARD=20 \
  -D CMAKE_CXX_STANDARD_REQUIRED=ON \
  -D CMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS:-} ${CXX_ARCH_FLAG} -ffast-math" \
  -D CMAKE_CXX_COMPILER=g++ \
  -D CMAKE_C_COMPILER=gcc \
  -D BUILD_SHARED_LIBS=ON \
  -D PKG_KOKKOS=ON \
  -D PKG_KSPACE=ON \
  -D FFT_KOKKOS=CUFFT \
  -D Kokkos_ENABLE_SERIAL=ON \
  -D Kokkos_ENABLE_OPENMP=ON \
  -D BUILD_OMP=ON \
  -D BUILD_MPI=ON \
  -D SYMMETRIX_KOKKOS=ON \
  -D Kokkos_ENABLE_CUDA=ON \
  -D "${KOKKOS_GPU_ARCH}=ON" \
  -D SYMMETRIX_SPHERICART_CUDA=ON \
  -D Kokkos_ENABLE_CUDA_UVM=no \
  -D PKG_EXTRA-FIX=yes \
  -D PKG_EXTRA-PAIR=yes \
  -D PKG_MC=yes \
  -D PKG_EXTRA-DUMP=yes \
  -D PKG_MOLECULE=yes \
  -D "Kokkos_ARCH_NATIVE=${KOKKOS_ARCH_NATIVE}" \
  -D Kokkos_ENABLE_AGGRESSIVE_VECTORIZATION=ON \
  "${cmake_extra[@]}" \
  -S "$LAMMPS_DIR/cmake" \
  -D CMAKE_INSTALL_PREFIX="$INSTALL_DIR" 2>&1 | tee "$BASE_DIR/cmake.log"

cmake --build "$BUILD_DIR" -j "$JOBS"
cmake --install "$BUILD_DIR"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -n "${MACHINE_NAME:-}" && -d "${REPO_ROOT}/${MACHINE_NAME}/build" ]]; then
  printf '%s\n' "$INSTALL_DIR" > "${REPO_ROOT}/${MACHINE_NAME}/build/.lammps-install-dir"
fi
echo "Installed LAMMPS to: ${INSTALL_DIR}"
