# Shared environment setup and LAMMPS + Kokkos + Symmetrix launch command.
# Source this file from run scripts (e.g. run.sh, run-max.sh).
#
# Required variables before calling init_lmp_env:
#   REPO_ROOT    - path to mace-benchmark repository root
#   MACHINE_NAME - machine profile name under templates/machines/
#   SYSTEM_KEY   - system directory name under templates/systems/
#
# Optional overrides:
#   LMP_DIR         - LAMMPS install prefix containing bin/lmp and lib*/
#   LMP_BIN         - direct path to the lmp executable (takes precedence over LMP_DIR)
#   OMP_NUM_THREADS - OpenMP threads per MPI rank (default: machine DEFAULT_OMP_THREADS)
#   INPUT_FILE      - LAMMPS input filename (default: in.${SYSTEM_NAME})
#   KOKKOS_PK_ARGS  - arguments for `-pk kokkos` (default: "newton on neigh half gpu/aware on")

_resolve_lmp_bin() {
  local user_lmp_dir="$1"
  local user_lmp_bin="$2"
  local env_lmp_dir="$3"
  local checked=()

  if [[ -n "$user_lmp_bin" ]]; then
    if [[ -x "$user_lmp_bin" ]]; then
      LMP_BIN="$user_lmp_bin"
      if [[ -z "$user_lmp_dir" ]]; then
        LMP_DIR="$(cd "$(dirname "$LMP_BIN")/.." && pwd)"
      else
        LMP_DIR="$user_lmp_dir"
      fi
      return 0
    fi
    echo "Error: LMP_BIN is not executable: $user_lmp_bin" >&2
    return 1
  fi

  if [[ -n "$user_lmp_dir" ]]; then
    checked+=("${user_lmp_dir}/bin/lmp (LMP_DIR)")
    if [[ -x "${user_lmp_dir}/bin/lmp" ]]; then
      LMP_DIR="$user_lmp_dir"
      LMP_BIN="${user_lmp_dir}/bin/lmp"
      return 0
    fi
    echo "Error: LMP_DIR/bin/lmp not found or not executable: ${user_lmp_dir}/bin/lmp" >&2
    return 1
  fi

  local marker_file="${REPO_ROOT}/${MACHINE_NAME}/build/.lammps-install-dir"
  if [[ -r "$marker_file" ]]; then
    local rec_dir
    rec_dir="$(head -n 1 "$marker_file" | tr -d '\r')"
    if [[ -n "$rec_dir" ]]; then
      checked+=("${rec_dir}/bin/lmp (from ${marker_file})")
      if [[ -x "${rec_dir}/bin/lmp" ]]; then
        LMP_DIR="$rec_dir"
        LMP_BIN="${rec_dir}/bin/lmp"
        return 0
      fi
    fi
  fi

  local candidate
  for candidate in \
    "${REPO_ROOT}/${MACHINE_NAME}/build/lammps-symmetrix-gpu" \
    "${REPO_ROOT}/${MACHINE_NAME}/lammps-symmetrix-gpu" \
    "${REPO_ROOT}/lammps-symmetrix-gpu" \
    "${REPO_ROOT}/build/lammps-symmetrix-gpu"; do
    checked+=("${candidate}/bin/lmp")
    if [[ -x "${candidate}/bin/lmp" ]]; then
      LMP_DIR="$candidate"
      LMP_BIN="${candidate}/bin/lmp"
      return 0
    fi
  done

  if [[ -n "$env_lmp_dir" ]]; then
    checked+=("${env_lmp_dir}/bin/lmp (machine profile)")
    if [[ -x "${env_lmp_dir}/bin/lmp" ]]; then
      LMP_DIR="$env_lmp_dir"
      LMP_BIN="${env_lmp_dir}/bin/lmp"
      return 0
    fi
  fi

  local path_lmp
  if path_lmp="$(command -v lmp 2>/dev/null)" && [[ -x "$path_lmp" ]]; then
    LMP_BIN="$path_lmp"
    LMP_DIR="$(cd "$(dirname "$path_lmp")/.." && pwd)"
    return 0
  fi
  checked+=("lmp on PATH")

  echo "Error: Could not locate an executable LAMMPS binary (lmp). Checked:" >&2
  printf '  - %s\n' "${checked[@]}" >&2
  echo "Hint: Build LAMMPS or pass LMP_DIR=/path/to/lammps-symmetrix-gpu or LMP_BIN=/path/to/lmp" >&2
  return 1
}

init_lmp_env() {
  local user_lmp_dir="${LMP_DIR:-}"
  local user_lmp_bin="${LMP_BIN:-}"

  # shellcheck disable=SC1090
  source "${REPO_ROOT}/templates/machines/${MACHINE_NAME}.env"
  # shellcheck disable=SC1090
  source "${REPO_ROOT}/templates/systems/${SYSTEM_KEY}/system.env"

  local env_lmp_dir="${LMP_DIR:-}"
  load_run_env

  _resolve_lmp_bin "$user_lmp_dir" "$user_lmp_bin" "$env_lmp_dir" || exit 1

  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${DEFAULT_OMP_THREADS:-8}}"
  export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
  export OMP_PLACES="${OMP_PLACES:-threads}"
  if [[ -n "${LMP_DIR:-}" ]]; then
    export LMP_DIR
    export LD_LIBRARY_PATH="${LMP_DIR}/lib64:${LMP_DIR}/lib:${LD_LIBRARY_PATH:-}"
  fi
  export LMP_BIN
  echo "Using LAMMPS: ${LMP_BIN}"

  N="${1:-1}"
  NODES="${SLURM_JOB_NUM_NODES:-${2:-1}}"
  PPN="$N"
  NP=$((NODES * PPN))

  INPUT_FILE="${INPUT_FILE:-in.${SYSTEM_NAME}}"
  KOKKOS_PK_ARGS="${KOKKOS_PK_ARGS:-newton on neigh half gpu/aware on}"
}

lmp_log_file() {
  local rx=$1 ry=$2 rz=$3
  echo "log-symmetrix-${SYSTEM_NAME}-${rx}x${ry}x${rz}.G-${NP}-t${OMP_NUM_THREADS}"
}

# Usage: run_lmp_grid <rx> <ry> <rz> [extra_lmp_args...]
run_lmp_grid() {
  local rx=$1 ry=$2 rz=$3
  shift 3
  local log_file
  log_file="$(lmp_log_file "$rx" "$ry" "$rz")"

  if [[ -f "$log_file" ]]; then
    return 0
  fi

  echo "Running ${SYSTEM_NAME} grid=${rx}x${ry}x${rz} GPUs=${NP} (nodes=${NODES}, ppn=${PPN}, omp=${OMP_NUM_THREADS})"
  # shellcheck disable=SC2086
  launch_lmp "$NP" "$PPN" "$OMP_NUM_THREADS" "$LMP_BIN" \
    -v repx "$rx" -v repy "$ry" -v repz "$rz" \
    -k on g "$PPN" t "$OMP_NUM_THREADS" -sf kk -pk kokkos $KOKKOS_PK_ARGS \
    -in "$INPUT_FILE" -log "$log_file" "$@"
}
