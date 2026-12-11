#!/usr/bin/env bash
# Parameterized installer for a micromamba + uv environment with janus-core & MACE
#
# Usage:
#   ./janus-install.sh [env_name]
# Optional environment overrides:
#   PY_VER (3.14), CUEQ_VER (0.14.0), TORCH_VER (2.15.0), CUDA_TAG (cu130)
set -euo pipefail

# shellcheck disable=SC1090
source ~/.bashrc

PY_VER="${PY_VER:-3.14}"
CUEQ_VER="${CUEQ_VER:-0.14.0}"
TORCH_VER="${TORCH_VER:-2.15.0}"
CUDA_TAG="${CUDA_TAG:-cu130}"

ENV_NAME="${1:-janus}"
if [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
  micromamba deactivate
fi

ENV_PATH=$(micromamba info -n "$ENV_NAME" 2>/dev/null | awk '/location/ {print $4}' || true)
echo "Existing env path: ${ENV_PATH:-<none>}"
if [[ -n "$ENV_PATH" && -d "$ENV_PATH" ]]; then
  rm -rf "$ENV_PATH"
fi

micromamba env remove -y -n "$ENV_NAME" 2>/dev/null || true
micromamba create -y -n "$ENV_NAME"
micromamba activate "$ENV_NAME"

micromamba install -y "python==${PY_VER}" uv -c conda-forge

uv pip install 'janus-core[mace,visualisation]@git+https://github.com/stfc/janus-core.git'
uv pip install git+https://github.com/ACEsuit/mace.git@main
uv pip install graph_longrange==0.4.4
uv pip install -U "torch==${TORCH_VER}" torchvision

# CUDA speed-up for MACE
uv pip install \
  "cuequivariance==${CUEQ_VER}" \
  "cuequivariance-torch==${CUEQ_VER}" \
  "cuequivariance-ops-torch-${CUDA_TAG:0:4}==${CUEQ_VER}"

# Dispersion and plotting extras
uv pip install -U git+https://github.com/CheukHinHoJerry/torch-dftd.git
uv pip install scikit-learn altair fpsample vl-convert-python lavello_mlips
