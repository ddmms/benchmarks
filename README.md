# MACE / LAMMPS-Symmetrix Benchmarks

Structured benchmark templates, build scripts, and historical HPC runs for **LAMMPS + Kokkos + Symmetrix (MACE)** across clusters.

## Repository Layout

```text
mace-benchmark/
├── models/                       # Shared MACE foundation models (.model)
├── templates/
│   ├── build/                    # Parameterized build & environment installers
│   │   ├── build-symmetrix-gpu.sh
│   │   ├── janus-install.sh
│   │   └── symmetrix-ase.sh
│   ├── lammps-symmetrix/         # LAMMPS + Symmetrix benchmark templates
│   │   ├── lammps-launch.sh      # Shared env setup & LAMMPS-Kokkos launch command
│   │   ├── in.lammps.tmpl        # Generic NVT MD benchmark input
│   │   ├── run.sh.tmpl           # Strong & weak scaling sweep runner
│   │   ├── run-max.sh.tmpl       # Single-grid / max-size memory probe
│   │   ├── convert.sh.tmpl       # symmetrix_extract_mace conversion script
│   │   └── ase-check.py.tmpl     # Optional ASE MACEFoundation sanity check
│   ├── machines/                 # Cluster profiles (modules, Kokkos arch, MPI launcher)
│   │   ├── mary-coombs.env       # H100 (sm_90), NVHPC 25.11, HPC-X mpirun
│   │   ├── scarf.env             # A100 (sm_80), Zen2, Spack OpenMPI, srun
│   │   └── template.env          # Blank profile for onboarding a new cluster
│   └── systems/                  # Canonical benchmark systems (.data + system.env)
│       ├── diamond/              # 64-atom C cell
│       ├── nacl/                 # 8-atom NaCl cell
│       ├── water/                # 192-atom (64 H2O) liquid water box
│       ├── uio66/                # 456-atom UiO-66 MOF cell
│       └── template/             # Blank system.env for onboarding a new system
├── scripts/
│   ├── new_benchmark.py          # Scaffolds a run folder from templates/
│   ├── analyze_logs.py           # Parses log-* files into CSV, Markdown, plots & PDF
│   └── machine_report.py         # Auto-discovers machine runs & hardware.info into a unified report
├── mary-coombs/
│   ├── build/                    # Site-specific build scripts for Mary Coombs
│   └── runs/                     # Completed H100 benchmark runs & logs
└── scarf/
    ├── build/                    # Site-specific build scripts for SCARF
    └── runs/                     # Completed A100 benchmark runs & logs
```

## Quick Start

### 1. Build LAMMPS + Symmetrix (GPU)

Use the parameterized build templates with a machine profile:

```bash
# Build LAMMPS + Kokkos + Symmetrix GPU
./templates/build/build-symmetrix-gpu.sh templates/machines/mary-coombs.env 16

# Build Python/ASE Symmetrix environment (also installs janus-core + MACE)
./templates/build/symmetrix-ase.sh templates/machines/mary-coombs.env symmetrix
```

### 2. Scaffold a New Benchmark Run

List available machines, systems, and models:

```bash
uv run scripts/new_benchmark.py --list
```

Create a ready-to-run benchmark directory under `<machine>/runs/`:

```bash
uv run scripts/new_benchmark.py \
  --machine mary-coombs \
  --system water \
  --model models/mace-mh-1.model \
  --head omol
```

For **MACE-POLAR** (`symmetrix/mace/polar/cuda`, supported on `water` and `uio66` and requiring `-D PKG_KSPACE=ON -D FFT_KOKKOS=CUFFT` in the LAMMPS build scripts):

```bash
uv run scripts/new_benchmark.py \
  --machine mary-coombs \
  --system water \
  --model models/MACE-POLAR-1-M.model

uv run scripts/new_benchmark.py \
  --machine mary-coombs \
  --system uio66 \
  --model models/MACE-POLAR-1-M.model
```

Optional polar tuning flags: `--polar`, `--polar-charge`, `--polar-spin`, `--polar-mesh`, `--polar-order`, `--polar-grid lammps|local`, `--polar-float32-mixed`, `--polar-direct`, `--polar-cpu`, and `--pair-style`.

Then convert the model and launch the sweep:

```bash
cd mary-coombs/runs/run-water-mh-1-omol-h100
./convert.sh
./run.sh 1 1      # 1 GPU, 1 node
./run.sh 4 1      # 4 GPUs, 1 node
./run-max.sh 1 1  # probe maximum single-GPU grid
```

`run.sh` / `run-max.sh` auto-discover the LAMMPS binary from the build script's recorded install path (`.lammps-install-dir`), repo-local `lammps-symmetrix-gpu/` directories, or `PATH`. Override at runtime if needed via `LMP_DIR=/path/to/lammps-symmetrix-gpu ./run.sh 1 1` or `LMP_BIN=/path/to/lmp ./run.sh 1 1`.

### 3. Analyze Benchmark Logs

```bash
uv run scripts/analyze_logs.py \
  --dir mary-coombs/runs/run-diamond-0b3-h100 \
  --out-dir mary-coombs/runs/run-diamond-0b3-h100/benchmark_results \
  --gpus-per-node 4
```

Pass `--render-pdf` to compile `summary.qmd` to PDF via Quarto/Typst.

#### Machine-Wide Comprehensive Report

Auto-discover all run suites and `hardware.info` under a machine folder (overlaying multiple models and systems on shared figures):

```bash
uv run scripts/machine_report.py mary-coombs --render-html --render-pdf
```

Outputs `all_runs.csv`, `model_comparison.csv`, `summary.md`, `report.qmd`, `report.pdf` (`--render-pdf`), `report.html` (`--render-html` / `--html`, using Vega-Lite / Altair interactive graphs with hover tooltips and `--offline-charts` for zero-CDN offline interactive SVG), and `plots/` under `<machine>/report/` (override with `--out-dir`).

To publish the standalone HTML report to GitHub Pages (`docs/`), pass `--publish-pages`:

```bash
uv run scripts/machine_report.py mary-coombs --render-html --publish-pages docs
```

This writes `docs/<machine>/index.html`, updates the landing page `docs/index.html` and `docs/.nojekyll`, and triggers [.github/workflows/pages.yml](.github/workflows/pages.yml) on push to `main`.

## Adding a New Cluster or System

- **New cluster**: copy `templates/machines/template.env` to `templates/machines/<cluster>.env` and fill in `LMP_DIR`, Kokkos/CUDA architecture flags, module loads, and `launch_lmp`.
- **New system**: create `templates/systems/<name>/` with your `.data` file and copy `templates/systems/template/system.env` to `templates/systems/<name>/system.env`.
- **New benchmark code** (e.g., `janus-md` or `lammps-mace`): add a sibling directory under `templates/<code-name>/`.
