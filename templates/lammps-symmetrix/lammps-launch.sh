# Shared environment setup and LAMMPS + Kokkos + Symmetrix launch command.
# Source this file from run scripts (e.g. run.sh, run-max.sh).
#
# Required variables before calling init_lmp_env:
#   REPO_ROOT    - path to mace-benchmark repository root
#   MACHINE_NAME - machine profile name under templates/machines/
#   SYSTEM_KEY   - system directory name under templates/systems/
#
# Optional overrides:
#   OMP_NUM_THREADS - OpenMP threads per MPI rank (default: machine DEFAULT_OMP_THREADS)
#   INPUT_FILE      - LAMMPS input filename (default: in.${SYSTEM_NAME})
#   KOKKOS_PK_ARGS  - arguments for `-pk kokkos` (default: "newton on neigh half gpu/aware on")

init_lmp_env() {
  # shellcheck disable=SC1090
  source "${REPO_ROOT}/templates/machines/${MACHINE_NAME}.env"
  # shellcheck disable=SC1090
  source "${REPO_ROOT}/templates/systems/${SYSTEM_KEY}/system.env"

  load_run_env

  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${DEFAULT_OMP_THREADS:-8}}"
  export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
  export OMP_PLACES="${OMP_PLACES:-threads}"
  export LD_LIBRARY_PATH="${LMP_DIR}/lib64:${LMP_DIR}/lib:${LD_LIBRARY_PATH:-}"
  LMP_BIN="${LMP_DIR}/bin/lmp"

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
