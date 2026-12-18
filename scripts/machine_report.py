#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""Auto-discover all benchmark runs for a machine directory, parse hardware.info,
and generate a comprehensive cross-system / cross-model scalability report
(CSV tables, Markdown summary, comparative plots, Quarto/Typst PDF, and interactive HTML).

Examples:
    uv run scripts/machine_report.py mary-coombs --render-html --render-pdf
    uv run scripts/machine_report.py --dir scarf --out-dir scarf/report --render-html
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_logs as al  # noqa: E402

SYSTEM_LABELS: dict[str, str] = {
    "diamond": "Diamond",
    "nacl": "NaCl",
    "water": "Water",
    "uio66": "UiO-66 (MOF)",
}

SYSTEM_ORDER: list[str] = ["diamond", "nacl", "water", "uio66"]

SYSTEM_COLORS: dict[str, str] = {
    "diamond": "#1f77b4",  # blue
    "nacl": "#2ca02c",     # green
    "water": "#ff7f0e",    # orange
    "uio66": "#9467bd",    # purple
}

EXTRA_PALETTE: list[str] = ["#d62728", "#8c564b", "#e377c2", "#17becf", "#7f7f7f"]

MODEL_STYLES: dict[str, dict[str, str]] = {
    "MACE-MP-0b3": {"ls": "-", "marker": "o", "color": "#1f77b4"},
    "MACE-MH-1": {"ls": "--", "marker": "s", "color": "#d62728"},
    "MACE-POLAR": {"ls": "-.", "marker": "^", "color": "#2ca02c"},
}


@dataclass
class HardwareProfile:
    machine_key: str
    machine_title: str
    hardware_info_path: Optional[str] = None
    machine_env_path: Optional[str] = None
    captured_at: str = ""
    driver_version: str = ""
    cuda_version: str = ""
    gpu_count: Optional[int] = None
    gpu_model: str = ""
    gpu_memory_mib: Optional[int] = None
    gpu_tdp_w: Optional[int] = None
    cpu_arch: str = ""
    cpu_model: str = ""
    cpu_sockets: Optional[int] = None
    cores_per_socket: Optional[int] = None
    threads_per_core: Optional[int] = None
    total_cpus: Optional[int] = None
    cpu_max_mhz: Optional[float] = None
    l1d_cache: str = ""
    l1i_cache: str = ""
    l2_cache: str = ""
    l3_cache: str = ""
    numa_nodes: Optional[int] = None
    numa_map: list[str] = None  # type: ignore[assignment]
    gpu_label_env: str = ""
    omp_threads_env: Optional[int] = None
    kokkos_arch: str = ""
    cuda_arch: str = ""
    mpi_launcher: str = ""
    build_modules: list[str] = None  # type: ignore[assignment]
    run_modules: list[str] = None  # type: ignore[assignment]
    software_stack: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.numa_map is None:
            self.numa_map = []
        if self.build_modules is None:
            self.build_modules = []
        if self.run_modules is None:
            self.run_modules = []
        if self.software_stack is None:
            self.software_stack = []


@dataclass
class EnrichedRecord:
    machine: str
    run_dir: str
    system_key: str
    system_label: str
    model_raw: str
    model_label: str
    model_family: str
    model_head: str
    filename: str
    status: str
    error_msg: str
    gpus: int
    nodes: int
    gpus_per_node: int
    mpi_tasks: int
    omp_threads: int
    mpi_grid: str
    repx: int
    repy: int
    repz: int
    rep_label: str
    atoms: int
    atoms_per_gpu: float
    eq_steps: Optional[int]
    prod_steps: Optional[int]
    used_phase: str
    loop_time_s: Optional[float]
    msteps_per_day: Optional[float]
    timesteps_per_s: Optional[float]
    ms_per_step: Optional[float]
    katom_step_per_s: Optional[float]
    katom_step_per_s_per_gpu: Optional[float]
    mem_mb_per_rank: Optional[float]
    ave_neighs: Optional[float]
    cutoff: Optional[float]
    lammps_version: str
    kokkos_version: str
    wall_time: str
    mtime: float


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _title_machine(machine_key: str) -> str:
    special = {"scarf": "SCARF", "mary-coombs": "Mary Coombs"}
    if machine_key.lower() in special:
        return special[machine_key.lower()]
    return machine_key.replace("-", " ").replace("_", " ").title()


def canonical_system(raw: str) -> tuple[str, str]:
    key = raw.strip().lower()
    if key in ("mof", "uio66", "uio-66"):
        return "uio66", SYSTEM_LABELS["uio66"]
    if key in SYSTEM_LABELS:
        return key, SYSTEM_LABELS[key]
    return key, raw.strip().replace("-", " ").replace("_", " ").title()


def parse_model_info(model_raw: str, run_dir_name: str) -> tuple[str, str, str]:
    """Return (model_label, model_family, model_head) from JSON model name or run dir."""
    src = model_raw if model_raw and model_raw != "unknown" else run_dir_name
    stem = Path(src).stem

    if "mace-mp-0b3" in stem or "-0b3-" in stem or stem.endswith("-0b3"):
        return "MACE-MP-0b3", "MACE-MP-0b3", ""

    m_polar = re.search(r"(?:mace-)?polar(?:[-_](\d+)(?:[-_]([a-z0-9]+))?)?", stem, re.I)
    if m_polar and "polar" in stem.lower():
        ver = m_polar.group(1)
        size = (m_polar.group(2) or "").upper()
        if ver and size and size not in ("H", "C", "O", "NA", "CL", "ZR", "1", "8"):
            family = f"MACE-POLAR-{ver}"
            return f"{family}-{size}", family, size
        if ver:
            family = f"MACE-POLAR-{ver}"
            return family, family, ""
        return "MACE-POLAR", "MACE-POLAR", ""

    m_dir_polar = re.search(r"polar(?:[-_](\d+)(?:[-_]([a-z0-9]+?))?)?(?:-(?:h100|a100|gpu|b200))?$", run_dir_name, re.I)
    if m_dir_polar and "polar" in run_dir_name.lower():
        ver = m_dir_polar.group(1)
        size = (m_dir_polar.group(2) or "").upper()
        if ver and size:
            family = f"MACE-POLAR-{ver}"
            return f"{family}-{size}", family, size
        if ver:
            family = f"MACE-POLAR-{ver}"
            return family, family, ""
        return "MACE-POLAR", "MACE-POLAR", ""

    m_mh = re.search(r"mace-mh-(\d+)-([a-z0-9_]+)", stem, re.I)
    if m_mh:
        ver, candidate = m_mh.group(1), m_mh.group(2).lower()
        family = f"MACE-MH-{ver}"
        # Filter out trailing element-tag tokens if head was omitted
        if candidate not in ("h", "c", "o", "na", "cl", "zr", "1", "8"):
            return f"{family} ({candidate})", family, candidate
        return family, family, ""

    m_dir_mh = re.search(r"mh-(\d+)-([a-z0-9_]+?)(?:-(?:h100|a100|gpu|b200))?$", run_dir_name, re.I)
    if m_dir_mh:
        family = f"MACE-MH-{m_dir_mh.group(1)}"
        head = m_dir_mh.group(2).lower()
        return f"{family} ({head})", family, head

    # Generic fallback: strip trailing element / atomic-number / GPU suffixes
    clean = re.sub(r"^(?:run-[^-]+-)", "", stem)
    clean = re.sub(r"(?:-(?:[A-Z][a-z]?|\d+))+$", "", clean)
    clean = re.sub(r"-(?:h100|a100|gpu)$", "", clean, flags=re.I)
    if not clean:
        clean = stem
    return clean, clean, ""


def _extract_bash_func(text: str, func_name: str) -> str:
    """Extract the body of a top-level bash function from shell script text."""
    m = re.search(rf"^{re.escape(func_name)}\s*\(\)\s*\{{(.*?)^\}}", text, re.S | re.M)
    return m.group(1) if m else ""


def _extract_modules(text: str) -> list[str]:
    """Parse non-commented `module load` specs and HPC-X versions from shell text."""
    mods: list[str] = []
    for mod_line in re.findall(r"^[ \t]*module\s+load\s+([^\n]+)", text, re.M):
        clean_line = mod_line.split("#", 1)[0]
        for tok in clean_line.split():
            if tok and not tok.startswith("-") and tok not in mods:
                mods.append(tok)
    hpcx_m = re.search(r"/(hpcx-[0-9.]+)", text)
    if hpcx_m and hpcx_m.group(1) not in mods:
        mods.append(hpcx_m.group(1))
    return mods


def _format_modules_summary(hw: HardwareProfile, as_html: bool = False) -> str:
    """Format build and runtime modules for the Summary section."""
    wrap = (lambda s: f"<code>{html.escape(s)}</code>") if as_html else (lambda s: f"`{s}`")
    b = hw.build_modules
    r = hw.run_modules
    if b and r and b != r:
        return f"build: {', '.join(wrap(m) for m in b)}; runtime: {', '.join(wrap(m) for m in r)}"
    mods = b or r or hw.software_stack
    if mods:
        return ", ".join(wrap(m) for m in mods)
    return ""


def _rel_display_path(path: Path, machine_dir: Path) -> str:
    for base in (REPO_ROOT, machine_dir):
        try:
            return str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)


def collect_machine_scripts(
    machine_dir: Path,
    hw: HardwareProfile,
    run_dirs: list[str],
) -> dict[str, list[dict]]:
    """Collect build scripts, machine/launcher scripts, and per-run scripts & LAMMPS inputs."""
    bundle: dict[str, list[dict]] = {"build": [], "launcher": [], "runs": []}

    build_dir = machine_dir / "build"
    build_files: list[Path] = []
    if build_dir.is_dir():
        build_files = sorted(
            build_dir.glob("*.sh"),
            key=lambda p: (0 if p.name == "build-symmetrix-gpu.sh" else 1, p.name),
        )
    elif (REPO_ROOT / "templates" / "build").is_dir():
        build_files = sorted((REPO_ROOT / "templates" / "build").glob("*.sh"))

    for bf in build_files:
        bundle["build"].append(
            {
                "title": bf.name,
                "rel_path": _rel_display_path(bf, machine_dir),
                "lang": "bash",
                "content": bf.read_text(errors="replace").rstrip(),
            }
        )

    launcher_candidates: list[Path] = []
    if hw.machine_env_path:
        launcher_candidates.append(Path(hw.machine_env_path))
    shared_launch = REPO_ROOT / "templates" / "lammps-symmetrix" / "lammps-launch.sh"
    if shared_launch.is_file():
        launcher_candidates.append(shared_launch)
    for lf in launcher_candidates:
        if lf.is_file():
            bundle["launcher"].append(
                {
                    "title": lf.name,
                    "rel_path": _rel_display_path(lf, machine_dir),
                    "lang": "bash",
                    "content": lf.read_text(errors="replace").rstrip(),
                }
            )

    runs_root = machine_dir / "runs" if (machine_dir / "runs").is_dir() else machine_dir
    for rdir_name in sorted(run_dirs):
        rdir = runs_root / rdir_name
        if not rdir.is_dir():
            continue
        files_in_suite: list[Path] = []
        for name in ("run.sh", "run-max.sh", "convert.sh"):
            cand = rdir / name
            if cand.is_file():
                files_in_suite.append(cand)
        for cand in sorted(rdir.glob("run-*.sh")):
            if cand.name != "run-max.sh" and cand not in files_in_suite:
                files_in_suite.append(cand)
        for cand in sorted(rdir.glob("in.*")):
            if cand.is_file():
                files_in_suite.append(cand)
        for cand in sorted(rdir.glob("*.data")):
            if cand.is_file() and cand not in files_in_suite:
                files_in_suite.append(cand)

        for sf in files_in_suite:
            if sf.name.startswith("in."):
                lang = "lammps"
            elif sf.suffix == ".data":
                lang = "text"
            else:
                lang = "bash"
            bundle["runs"].append(
                {
                    "suite": rdir_name,
                    "title": sf.name,
                    "rel_path": _rel_display_path(sf, machine_dir),
                    "lang": lang,
                    "content": sf.read_text(errors="replace").rstrip(),
                }
            )

    return bundle


def parse_hardware_info(
    machine_dir: Path, machine_key: str
) -> tuple[HardwareProfile, Optional[Path]]:
    """Parse hardware.info and templates/machines/<machine>.env if present."""
    profile = HardwareProfile(
        machine_key=machine_key,
        machine_title=_title_machine(machine_key),
    )

    hw_candidates = [
        machine_dir / "hardware.info",
        machine_dir / "runs" / "hardware.info",
    ]
    hw_path = next((p for p in hw_candidates if p.is_file()), None)
    if hw_path is not None:
        profile.hardware_info_path = str(hw_path)
        text = hw_path.read_text(errors="replace")

        # Timestamp from nvidia-smi header
        ts_m = re.search(
            r"^((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\w+\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\d{4})",
            text,
            re.M,
        )
        if ts_m:
            profile.captured_at = ts_m.group(1)

        drv_m = re.search(r"Driver Version:\s*(\S+)\s+CUDA Version:\s*(\S+)", text)
        if drv_m:
            profile.driver_version = drv_m.group(1)
            profile.cuda_version = drv_m.group(2)

        # GPU rows in nvidia-smi table
        gpu_rows = re.findall(
            r"^\|\s*(\d+)\s+(NVIDIA\s+[^|\n]+?)\s+(?:On|Off)\s*\|",
            text,
            re.M,
        )
        pwr_mem_rows = re.findall(
            r"\|\s*(?:N/A|\d+%)\s+\d+C\s+P\d+\s+\d+W\s*/\s*(\d+)W\s*\|\s*\d+MiB\s*/\s*(\d+)MiB",
            text,
        )
        if gpu_rows:
            profile.gpu_count = len(gpu_rows)
            models = []
            for _, name in gpu_rows:
                n = re.sub(r"\s+", " ", name.strip())
                if n not in models:
                    models.append(n)
            profile.gpu_model = ", ".join(models)
        if pwr_mem_rows:
            profile.gpu_tdp_w = int(pwr_mem_rows[0][0])
            profile.gpu_memory_mib = int(pwr_mem_rows[0][1])

        # lscpu fields
        def _lscpu(label: str) -> str:
            m = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, re.M)
            return m.group(1).strip() if m else ""

        profile.cpu_arch = _lscpu("Architecture")
        profile.cpu_model = _lscpu("Model name")
        if _lscpu("Socket(s)").isdigit():
            profile.cpu_sockets = int(_lscpu("Socket(s)"))
        if _lscpu("Core(s) per socket").isdigit():
            profile.cores_per_socket = int(_lscpu("Core(s) per socket"))
        if _lscpu("Thread(s) per core").isdigit():
            profile.threads_per_core = int(_lscpu("Thread(s) per core"))
        if _lscpu("CPU(s)").isdigit():
            profile.total_cpus = int(_lscpu("CPU(s)"))
        max_mhz = _lscpu("CPU max MHz")
        if max_mhz:
            try:
                profile.cpu_max_mhz = float(max_mhz)
            except ValueError:
                pass
        profile.l1d_cache = _lscpu("L1d cache")
        profile.l1i_cache = _lscpu("L1i cache")
        profile.l2_cache = _lscpu("L2 cache")
        profile.l3_cache = _lscpu("L3 cache")
        if _lscpu("NUMA node(s)").isdigit():
            profile.numa_nodes = int(_lscpu("NUMA node(s)"))
        numa_lines = re.findall(r"^(NUMA node\d+ CPU\(s\):\s*.+)$", text, re.M)
        if numa_lines:
            profile.numa_map = [line.strip() for line in numa_lines]

        # Fallback from hwloc / lstopo summary if lscpu lines absent
        if profile.cpu_sockets is None:
            m = re.search(r"depth 1:\s*(\d+)\s+Package", text)
            if m:
                profile.cpu_sockets = int(m.group(1))
        if profile.total_cpus is None:
            m = re.search(r"depth \d+:\s*(\d+)\s+PU\b", text)
            if m:
                profile.total_cpus = int(m.group(1))
        if profile.numa_nodes is None:
            m = re.search(r"Special depth -3:\s*(\d+)\s+NUMANode", text)
            if m:
                profile.numa_nodes = int(m.group(1))

    # Supplement from templates/machines/<machine>.env
    env_path = REPO_ROOT / "templates" / "machines" / f"{machine_key}.env"
    if env_path.is_file():
        profile.machine_env_path = str(env_path)
        env_text = env_path.read_text(errors="replace")

        def _env_val(key: str) -> str:
            m = re.search(rf'^{key}=(?:"([^"]*)"|\'([^\']*)\'|([^\s#]+))', env_text, re.M)
            if not m:
                return ""
            return next(g for g in m.groups() if g is not None)

        profile.gpu_label_env = _env_val("GPU_LABEL")
        gpnode = _env_val("GPUS_PER_NODE")
        if gpnode.isdigit() and profile.gpu_count is None:
            profile.gpu_count = int(gpnode)
        omp = _env_val("DEFAULT_OMP_THREADS")
        if omp.isdigit():
            profile.omp_threads_env = int(omp)
        profile.kokkos_arch = _env_val("KOKKOS_GPU_ARCH")
        profile.cuda_arch = _env_val("CUDA_ARCH")

        if "mpirun " in env_text:
            profile.mpi_launcher = "mpirun"
        elif "srun " in env_text:
            profile.mpi_launcher = "srun"

        b_mods: list[str] = []
        build_body = _extract_bash_func(env_text, "load_build_env")
        for m in _extract_modules(build_body or env_text):
            if m not in b_mods:
                b_mods.append(m)
        gpu_build_sh = machine_dir / "build" / "build-symmetrix-gpu.sh"
        if gpu_build_sh.is_file():
            for m in _extract_modules(gpu_build_sh.read_text(errors="replace")):
                if m not in b_mods:
                    b_mods.append(m)

        r_mods: list[str] = []
        run_body = _extract_bash_func(env_text, "load_run_env")
        for m in _extract_modules(run_body or env_text):
            if m not in r_mods:
                r_mods.append(m)

        profile.build_modules = b_mods
        profile.run_modules = r_mods
        stack: list[str] = []
        for m in b_mods + r_mods:
            if m not in stack:
                stack.append(m)
        profile.software_stack = stack

    else:
        gpu_build_sh = machine_dir / "build" / "build-symmetrix-gpu.sh"
        if gpu_build_sh.is_file():
            profile.build_modules = _extract_modules(gpu_build_sh.read_text(errors="replace"))
        runs_root = machine_dir / "runs" if (machine_dir / "runs").is_dir() else machine_dir
        r_mods_fb: list[str] = []
        if runs_root.is_dir():
            for sh in sorted(runs_root.glob("*/run*.sh")):
                for m in _extract_modules(sh.read_text(errors="replace")):
                    if m not in r_mods_fb:
                        r_mods_fb.append(m)
        profile.run_modules = r_mods_fb
        stack_fb: list[str] = []
        for m in profile.build_modules + profile.run_modules:
            if m not in stack_fb:
                stack_fb.append(m)
        profile.software_stack = stack_fb

    return profile, hw_path


def infer_system_from_dir(run_dir: Path, log_paths: list[Path]) -> tuple[str, str]:
    """Infer canonical (system_key, system_label) for a benchmark run directory."""
    run_sh = run_dir / "run.sh"
    if run_sh.is_file():
        m = re.search(r'^SYSTEM_KEY="([^"]+)"', run_sh.read_text(errors="replace"), re.M)
        if m:
            return canonical_system(m.group(1))

    in_files = sorted(run_dir.glob("in.*"))
    if in_files:
        return canonical_system(in_files[0].name.removeprefix("in."))

    if log_paths:
        m = re.match(r"log-(?:symmetrix-)?([A-Za-z0-9_]+)-\d+x\d+x\d+", log_paths[0].name)
        if m:
            return canonical_system(m.group(1))

    m_dir = re.match(r"run-([^-]+)-", run_dir.name)
    if m_dir:
        return canonical_system(m_dir.group(1))

    return canonical_system(run_dir.name)


def parse_extra_log_meta(path: Path) -> tuple[Optional[float], Optional[float], str, str]:
    text = path.read_text(errors="replace")
    neigh_m = re.findall(r"Ave neighs/atom\s*=\s*([0-9.]+)", text)
    cut_m = re.search(r"master list distance cutoff\s*=\s*([0-9.]+)", text)
    lmp_m = re.search(r"^LAMMPS \(([^)]+)\)", text, re.M)
    kk_m = re.search(r"KOKKOS mode with Kokkos version ([0-9.]+)", text)
    return (
        float(neigh_m[-1]) if neigh_m else None,
        float(cut_m.group(1)) if cut_m else None,
        lmp_m.group(1) if lmp_m else "",
        kk_m.group(1) if kk_m else "",
    )


def _parse_bash_array(text: str, var_name: str) -> list[str]:
    """Extract quoted or bare tokens from a bash array assignment like VAR=( ... )."""
    m = re.search(rf"^{var_name}=\((.*?)\)", text, re.M | re.S)
    if not m:
        return []
    body = re.sub(r"#[^\n]*", "", m.group(1))
    tokens: list[str] = []
    for q1, q2, bare in re.findall(r'"([^"]+)"|\'([^\']+)\'|([^\s]+)', body):
        tok = q1 or q2 or bare
        if tok:
            tokens.append("x".join(tok.split()))
    return tokens


def load_template_grids() -> dict[str, dict[str, object]]:
    """Load allowed grid definitions per system_key from templates/systems/*/system.env."""
    sys_root = REPO_ROOT / "templates" / "systems"
    result: dict[str, dict[str, object]] = {}
    if not sys_root.is_dir():
        return result
    for sdir in sorted(sys_root.iterdir()):
        env_path = sdir / "system.env"
        if not sdir.is_dir() or not env_path.is_file():
            continue
        text = env_path.read_text(errors="replace")
        base_grids = set(_parse_bash_array(text, "CUBIC_GRIDS"))
        base_grids.update(_parse_bash_array(text, "EXTRA_GRIDS_1GPU"))
        weak_bases = [int(x) for x in _parse_bash_array(text, "WEAK_BASES") if x.isdigit()]
        extras_by_gpu: dict[int, set[str]] = {}
        for g_min in (2, 3, 4, 8, 16):
            extras_by_gpu[g_min] = set(_parse_bash_array(text, f"EXTRA_GRIDS_{g_min}GPU"))
        max_m = re.search(r'^MAX_GRID="([^"]+)"', text, re.M)
        max_grid = "x".join(max_m.group(1).split()) if max_m else ""
        result[sdir.name] = {
            "base": base_grids,
            "weak_bases": weak_bases,
            "extras": extras_by_gpu,
            "max_grid": max_grid,
        }
    return result


def filter_records_to_template_grids(records: list[EnrichedRecord]) -> list[EnrichedRecord]:
    """Filter parsed records to only grids defined in templates/systems/*/system.env."""
    spec_by_sys = load_template_grids()
    if not spec_by_sys:
        return records
    kept: list[EnrichedRecord] = []
    for r in records:
        spec = spec_by_sys.get(r.system_key)
        if spec is None:
            kept.append(r)
            continue
        allowed: set[str] = set(spec["base"])  # type: ignore[arg-type]
        if r.gpus == 1 and spec["max_grid"]:
            allowed.add(str(spec["max_grid"]))
        extras: dict[int, set[str]] = spec["extras"]  # type: ignore[assignment]
        for g_min, gset in extras.items():
            if r.gpus >= g_min:
                allowed.update(gset)
        for n in spec["weak_bases"]:  # type: ignore[attr-defined]
            if r.gpus >= 2:
                allowed.add(f"{n}x{n}x{2 * n}")
            if r.gpus >= 3:
                allowed.add(f"{n}x{n}x{3 * n}")
            if r.gpus >= 4:
                allowed.add(f"{2 * n}x{2 * n}x{n}")
            if r.gpus >= 8:
                allowed.add(f"{2 * n}x{2 * n}x{2 * n}")
            if r.gpus >= 16:
                allowed.add(f"{2 * n}x{2 * n}x{4 * n}")
        if r.rep_label in allowed:
            kept.append(r)
    return kept


def discover_and_parse(
    machine_dir: Path,
    pattern: str,
    gpus_per_node_override: Optional[int],
) -> tuple[HardwareProfile, int, list[EnrichedRecord]]:
    machine_key = machine_dir.resolve().name
    hw_profile, _ = parse_hardware_info(machine_dir, machine_key)
    gpus_per_node = gpus_per_node_override or hw_profile.gpu_count or al.DEFAULT_GPUS_PER_NODE

    runs_root = machine_dir / "runs" if (machine_dir / "runs").is_dir() else machine_dir
    run_dirs = sorted(
        d for d in runs_root.iterdir()
        if d.is_dir() and any(d.glob(pattern))
    )
    if not run_dirs:
        raise SystemExit(f"No benchmark run directories with '{pattern}' found under {runs_root}")

    enriched: list[EnrichedRecord] = []
    for rdir in run_dirs:
        log_paths = sorted(rdir.glob(pattern))
        system_key, system_label = infer_system_from_dir(rdir, log_paths)

        raw_records: list[al.RunRecord] = []
        extra_by_file: dict[str, tuple[Optional[float], Optional[float], str, str]] = {}
        for lp in log_paths:
            rec = al.parse_log(lp, default_gpus_per_node=gpus_per_node)
            raw_records.append(rec)
            extra_by_file[lp.name] = parse_extra_log_meta(lp)

        deduped = al.deduplicate_records(raw_records)
        # Fallback model from any valid log in the run directory
        dir_models = [r.model for r in deduped if r.model != "unknown"]
        fallback_model = dir_models[0] if dir_models else "unknown"

        for r in deduped:
            if r.status == "oom":
                continue
            m_raw = r.model if r.model != "unknown" else fallback_model
            m_label, m_family, m_head = parse_model_info(m_raw, rdir.name)
            ave_neighs, cutoff, lmp_ver, kk_ver = extra_by_file.get(
                r.filename, (None, None, "", "")
            )
            enriched.append(
                EnrichedRecord(
                    machine=machine_key,
                    run_dir=rdir.name,
                    system_key=system_key,
                    system_label=system_label,
                    model_raw=m_raw,
                    model_label=m_label,
                    model_family=m_family,
                    model_head=m_head,
                    filename=r.filename,
                    status=r.status,
                    error_msg=r.error_msg,
                    gpus=r.gpus,
                    nodes=r.nodes,
                    gpus_per_node=r.gpus_per_node,
                    mpi_tasks=r.mpi_tasks,
                    omp_threads=r.omp_threads,
                    mpi_grid=r.mpi_grid,
                    repx=r.repx,
                    repy=r.repy,
                    repz=r.repz,
                    rep_label=r.rep_label,
                    atoms=r.atoms,
                    atoms_per_gpu=r.atoms_per_gpu,
                    eq_steps=r.eq_steps,
                    prod_steps=r.prod_steps,
                    used_phase=r.used_phase,
                    loop_time_s=r.loop_time_s,
                    msteps_per_day=(r.timesteps_per_s * 86400.0) / 1e6 if r.timesteps_per_s is not None else None,
                    timesteps_per_s=r.timesteps_per_s,
                    ms_per_step=(1000.0 / r.timesteps_per_s) if (r.timesteps_per_s is not None and r.timesteps_per_s > 0) else None,
                    katom_step_per_s=r.katom_step_per_s,
                    katom_step_per_s_per_gpu=r.katom_step_per_s_per_gpu,
                    mem_mb_per_rank=r.mem_mb_per_rank,
                    ave_neighs=ave_neighs,
                    cutoff=cutoff,
                    lammps_version=lmp_ver,
                    kokkos_version=kk_ver,
                    wall_time=r.wall_time,
                    mtime=r.mtime,
                )
            )

    return hw_profile, gpus_per_node, enriched


def _to_run_record(e: EnrichedRecord) -> al.RunRecord:
    return al.RunRecord(
        filename=e.filename,
        status=e.status,
        error_msg=e.error_msg,
        model=e.model_raw,
        gpus=e.gpus,
        nodes=e.nodes,
        gpus_per_node=e.gpus_per_node,
        mpi_tasks=e.mpi_tasks,
        omp_threads=e.omp_threads,
        mpi_grid=e.mpi_grid,
        repx=e.repx,
        repy=e.repy,
        repz=e.repz,
        rep_label=e.rep_label,
        atoms=e.atoms,
        atoms_per_gpu=e.atoms_per_gpu,
        eq_steps=e.eq_steps,
        prod_steps=e.prod_steps,
        used_phase=e.used_phase,
        loop_time_s=e.loop_time_s,
        ns_per_day=e.msteps_per_day,
        hours_per_ns=None,
        timesteps_per_s=e.timesteps_per_s,
        katom_step_per_s=e.katom_step_per_s,
        katom_step_per_s_per_gpu=e.katom_step_per_s_per_gpu,
        pair_pct=None,
        neigh_pct=None,
        comm_pct=None,
        output_pct=None,
        modify_pct=None,
        other_pct=None,
        mem_mb_per_rank=e.mem_mb_per_rank,
        wall_time=e.wall_time,
        mtime=e.mtime,
    )


def ordered_systems(records: list[EnrichedRecord]) -> list[tuple[str, str]]:
    present = {r.system_key: r.system_label for r in records}
    out: list[tuple[str, str]] = []
    for k in SYSTEM_ORDER:
        if k in present:
            out.append((k, present.pop(k)))
    for k in sorted(present):
        out.append((k, present[k]))
    return out


def ordered_models(records: list[EnrichedRecord]) -> list[str]:
    """Sort model labels placing MACE-MP-0b3, MACE-MH-1, then MACE-POLAR variants."""
    labels = sorted({r.model_label for r in records})

    def _key(lbl: str) -> tuple[int, str]:
        low = lbl.lower()
        if "0b3" in low:
            return (0, lbl)
        if "mh-1" in low:
            return (1, lbl)
        if "polar" in low:
            return (2, lbl)
        return (3, lbl)

    return sorted(labels, key=_key)


def get_system_color(system_key: str, all_systems: list[tuple[str, str]]) -> str:
    if system_key in SYSTEM_COLORS:
        return SYSTEM_COLORS[system_key]
    idx = [k for k, _ in all_systems].index(system_key)
    return EXTRA_PALETTE[idx % len(EXTRA_PALETTE)]


def get_model_style(model_label: str, all_models: list[str]) -> dict[str, str]:
    idx = all_models.index(model_label) if model_label in all_models else 0
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    lss = ["-", "--", "-.", ":"]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    color = palette[idx % len(palette)]
    for fam, style in MODEL_STYLES.items():
        if model_label.startswith(fam):
            color = style["color"]
            break
    return {
        "ls": lss[idx % len(lss)],
        "marker": markers[idx % len(markers)],
        "color": color,
    }


def compute_series_stats(records: list[EnrichedRecord]) -> list[dict]:
    """Compute per-(system, model) summary metrics."""
    systems = ordered_systems(records)
    models = ordered_models(records)
    stats: list[dict] = []

    for sys_key, sys_label in systems:
        for m_label in models:
            sub = [r for r in records if r.system_key == sys_key and r.model_label == m_label]
            if not sub:
                continue
            comp = [r for r in sub if r.status == "completed"]
            other = [r for r in sub if r.status != "completed"]
            g1_comp = [r for r in comp if r.gpus == 1]
            g1_sat_runs = [
                r for r in g1_comp if r.atoms >= 10000 and r.katom_step_per_s is not None
            ]
            if not g1_sat_runs and g1_comp:
                g1_sat_runs = [r for r in g1_comp if r.katom_step_per_s is not None]
            g1_sat = (
                sum(r.katom_step_per_s for r in g1_sat_runs if r.katom_step_per_s) / len(g1_sat_runs)
                if g1_sat_runs
                else None
            )
            g1_max = max(g1_comp, key=lambda r: r.atoms) if g1_comp else None
            all_max = max(comp, key=lambda r: r.atoms) if comp else None
            peak = max(comp, key=lambda r: r.katom_step_per_s or 0.0) if comp else None
            neigh_vals = [r.ave_neighs for r in comp if r.ave_neighs is not None]
            ave_neigh = sum(neigh_vals) / len(neigh_vals) if neigh_vals else None
            gpu_counts = sorted({r.gpus for r in comp})

            stats.append(
                {
                    "system_key": sys_key,
                    "system_label": sys_label,
                    "model_label": m_label,
                    "model_family": sub[0].model_family,
                    "run_dir": sub[0].run_dir,
                    "total": len(sub),
                    "completed": len(comp),
                    "other": len(other),
                    "gpu_counts": gpu_counts,
                    "ave_neighs": ave_neigh,
                    "g1_sat_katom_s": g1_sat,
                    "g1_max_atoms": g1_max.atoms if g1_max else None,
                    "g1_max_rep": g1_max.rep_label if g1_max else "",
                    "g1_max_msteps_d": g1_max.msteps_per_day if g1_max else None,
                    "all_max_atoms": all_max.atoms if all_max else None,
                    "all_max_rep": all_max.rep_label if all_max else "",
                    "all_max_gpus": all_max.gpus if all_max else None,
                    "peak_katom_s": peak.katom_step_per_s if peak else None,
                    "peak_gpus": peak.gpus if peak else None,
                    "peak_rep": peak.rep_label if peak else "",
                    "peak_atoms": peak.atoms if peak else None,
                    "peak_msteps_d": peak.msteps_per_day if peak else None,
                }
            )
    return stats


def build_model_comparison(records: list[EnrichedRecord]) -> list[dict]:
    """Pair records at identical (system_key, rep_label, atoms, gpus) across models."""
    by_point: dict[tuple[str, str, int, int], dict[str, EnrichedRecord]] = defaultdict(dict)
    sys_labels: dict[str, str] = {}
    for r in records:
        sys_labels[r.system_key] = r.system_label
        by_point[(r.system_key, r.rep_label, r.atoms, r.gpus)][r.model_label] = r

    rows: list[dict] = []
    sys_idx = {k: i for i, (k, _) in enumerate(ordered_systems(records))}
    for (s_key, rep, atoms, gpus), mmap in sorted(
        by_point.items(), key=lambda x: (sys_idx.get(x[0][0], 99), x[0][2], x[0][1], x[0][3])
    ):
        models_here = sorted(mmap.keys())
        base_m = next((m for m in models_here if "0b3" in m.lower()), models_here[0])
        base_r = mmap[base_m]
        for m_lbl, r in sorted(mmap.items()):
            ratio = None
            if (
                base_r.status == "completed"
                and r.status == "completed"
                and r.msteps_per_day
                and base_r.msteps_per_day
                and m_lbl != base_m
            ):
                ratio = base_r.msteps_per_day / r.msteps_per_day
            rows.append(
                {
                    "system_key": s_key,
                    "system_label": sys_labels[s_key],
                    "rep_label": rep,
                    "atoms": atoms,
                    "gpus": gpus,
                    "model_label": m_lbl,
                    "status": r.status,
                    "msteps_per_day": r.msteps_per_day,
                    "katom_step_per_s": r.katom_step_per_s,
                    "mem_mb_per_rank": r.mem_mb_per_rank,
                    "baseline_model": base_m,
                    "speedup_vs_model": ratio,
                }
            )
    return rows


def write_all_runs_csv(records: list[EnrichedRecord], out_path: Path) -> None:
    if not records:
        return
    fieldnames = [f for f in asdict(records[0]).keys() if f != "mtime"]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            d = asdict(r)
            d.pop("mtime", None)
            writer.writerow(d)


def write_model_comparison_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _init_plt_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _facet_dims(n_panels: int) -> tuple[int, int]:
    if n_panels <= 1:
        return 1, 1
    if n_panels <= 3:
        return 1, n_panels
    cols = 2
    rows = math.ceil(n_panels / cols)
    return rows, cols


def make_plots(
    hw: HardwareProfile,
    gpus_per_node: int,
    records: list[EnrichedRecord],
    series_stats: list[dict],
    plots_dir: Path,
) -> list[Path]:
    _init_plt_style()
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    systems = ordered_systems(records)
    models = ordered_models(records)
    completed = [r for r in records if r.status == "completed"]

    all_gpu_counts = sorted({r.gpus for r in completed})
    # Key GPU counts for general faceted plots: 1 GPU, single-node max, and multi-node if present
    key_gpus: list[int] = []
    if 1 in all_gpu_counts:
        key_gpus.append(1)
    single_node_max = max((g for g in all_gpu_counts if g <= gpus_per_node), default=None)
    if single_node_max and single_node_max not in key_gpus:
        key_gpus.append(single_node_max)
    multi_node_gpus = [g for g in all_gpu_counts if g > gpus_per_node]
    if multi_node_gpus:
        key_gpus.append(max(multi_node_gpus))
    if not key_gpus and all_gpu_counts:
        key_gpus = all_gpu_counts[:3]

    gpu_markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    gpu_lss = ["-", "--", ":", "-."]
    gpu_style = {
        g: {
            "ls": gpu_lss[i % len(gpu_lss)],
            "marker": gpu_markers[i % len(gpu_markers)],
            "alpha": 0.92,
            "lw": 1.9,
        }
        for i, g in enumerate(key_gpus)
    }

    model_palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    m_colors = {m: model_palette[i % len(model_palette)] for i, m in enumerate(models)}

    # ------------------------------------------------------------------
    # Plot 1: Faceted Simulation Speed (million steps/day) vs Atoms — All Models Overlaid
    # ------------------------------------------------------------------
    nrows, ncols = _facet_dims(len(systems))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.3 * ncols, 4.4 * nrows), squeeze=False, sharey=False
    )
    axes_flat = axes.ravel()
    for idx, (s_key, s_label) in enumerate(systems):
        ax = axes_flat[idx]
        for m_lbl in models:
            col = m_colors[m_lbl]
            for g in key_gpus:
                sub = sorted(
                    [
                        r for r in completed
                        if r.system_key == s_key and r.model_label == m_lbl and r.gpus == g
                    ],
                    key=lambda x: x.atoms,
                )
                if not sub:
                    continue
                st = gpu_style.get(g, {"ls": "-.", "marker": "D", "alpha": 0.9, "lw": 1.8})
                ax.plot(
                    [r.atoms for r in sub],
                    [r.msteps_per_day for r in sub],
                    color=col,
                    ls=st["ls"],
                    marker=st["marker"],
                    lw=st["lw"],
                    ms=4.3,
                    alpha=st["alpha"],
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(s_label, fontweight="bold")
        ax.set_xlabel("Number of Atoms")
        ax.set_ylabel("Simulation Speed (million steps / day)")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(al._fmt_atoms_short))

    for ax in axes_flat[len(systems):]:
        ax.axis("off")

    legend_handles = [
        mlines.Line2D([], [], color=m_colors[m], lw=2.3, label=m) for m in models
    ]
    for g in key_gpus:
        st = gpu_style.get(g, {"ls": "-.", "marker": "D"})
        legend_handles.append(
            mlines.Line2D(
                [], [], color="#444444", ls=st["ls"], marker=st["marker"], ms=5, lw=1.8,
                label=al._format_gpu_label(g, gpus_per_node),
            )
        )

    fig.suptitle(
        f"{hw.machine_title} — Simulation Speed vs. System Size (All Models)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=min(len(legend_handles), 6),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    p1 = plots_dir / "01_general_speed_vs_atoms.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Plot 2: Unified Throughput (katom-step/s) vs Atoms — All Systems & Models Together
    # ------------------------------------------------------------------
    panel_gpus = [g for g in [1, single_node_max] if g is not None]
    if not panel_gpus:
        panel_gpus = key_gpus[:2]
    panel_gpus = list(dict.fromkeys(panel_gpus))

    fig, axes = plt.subplots(1, len(panel_gpus), figsize=(6.8 * len(panel_gpus), 5.2), squeeze=False)
    for p_idx, g in enumerate(panel_gpus):
        ax = axes[0, p_idx]
        for s_key, s_label in systems:
            s_col = get_system_color(s_key, systems)
            for m_lbl in models:
                sub = sorted(
                    [
                        r for r in completed
                        if r.system_key == s_key and r.model_label == m_lbl and r.gpus == g
                    ],
                    key=lambda x: x.atoms,
                )
                if not sub:
                    continue
                mst = get_model_style(m_lbl, models)
                ax.plot(
                    [r.atoms for r in sub],
                    [r.katom_step_per_s for r in sub],
                    color=s_col,
                    ls=mst["ls"],
                    marker=mst["marker"],
                    lw=2.0,
                    ms=4.5,
                    alpha=0.92,
                )
        ax.set_xscale("log")
        ax.set_xlabel("Number of Atoms")
        ax.set_ylabel("Aggregate Throughput (katom-step / s)")
        ax.set_title(al._format_gpu_label(g, gpus_per_node), fontweight="bold")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(al._fmt_atoms_short))

    # Build clean dual legend: System (color) + Model (linestyle/marker)
    handles_2 = [
        mlines.Line2D([], [], color=get_system_color(sk, systems), lw=2.5, label=sl)
        for sk, sl in systems
    ]
    for m_lbl in models:
        mst = get_model_style(m_lbl, models)
        handles_2.append(
            mlines.Line2D(
                [], [], color="#333333", ls=mst["ls"], marker=mst["marker"], ms=5, lw=1.9,
                label=m_lbl,
            )
        )

    fig.suptitle(
        f"{hw.machine_title} — Aggregate Throughput Saturation Across All Systems & Models",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=handles_2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=min(len(handles_2), 7),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    p2 = plots_dir / "02_general_throughput_vs_atoms.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Plot 3: Summary Bar Chart (1G Sat Throughput, Peak Throughput, 1G Max Completed)
    # ------------------------------------------------------------------
    fig, (ax_sat, ax_peak, ax_cap) = plt.subplots(1, 3, figsize=(15.5, 4.9))
    x = np.arange(len(systems))
    n_models = max(len(models), 1)
    width = min(0.36, 0.76 / n_models)
    stats_map = {(st["system_key"], st["model_label"]): st for st in series_stats}

    for m_idx, m_lbl in enumerate(models):
        offset = (m_idx - (n_models - 1) / 2.0) * width
        col = m_colors[m_lbl]

        sat_vals = [
            (stats_map.get((sk, m_lbl), {}).get("g1_sat_katom_s") or 0.0)
            for sk, _ in systems
        ]
        peak_vals = [
            (stats_map.get((sk, m_lbl), {}).get("peak_katom_s") or 0.0)
            for sk, _ in systems
        ]
        cap_vals = [
            ((stats_map.get((sk, m_lbl), {}).get("g1_max_atoms") or 0) / 1000.0)
            for sk, _ in systems
        ]

        bars1 = ax_sat.bar(x + offset, sat_vals, width, color=col, alpha=0.9, label=m_lbl)
        bars2 = ax_peak.bar(x + offset, peak_vals, width, color=col, alpha=0.9, label=m_lbl)
        bars3 = ax_cap.bar(x + offset, cap_vals, width, color=col, alpha=0.9, label=m_lbl)

        for i, b in enumerate(bars1):
            v = sat_vals[i]
            if v > 0:
                ax_sat.text(
                    b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=7.8,
                )
        for i, b in enumerate(bars2):
            v = peak_vals[i]
            st = stats_map.get((systems[i][0], m_lbl), {})
            pg = st.get("peak_gpus")
            if v > 0:
                lbl = f"{v:.0f}\n({pg}G)" if pg else f"{v:.0f}"
                ax_peak.text(
                    b.get_x() + b.get_width() / 2, v, lbl,
                    ha="center", va="bottom", fontsize=7.3,
                )
        for i, b in enumerate(bars3):
            v = cap_vals[i]
            if v > 0:
                ax_cap.text(
                    b.get_x() + b.get_width() / 2, v, f"{v:.0f}k",
                    ha="center", va="bottom", fontsize=7.6,
                )

    for ax in (ax_sat, ax_peak, ax_cap):
        ax.set_xticks(x)
        ax.set_xticklabels([sl for _, sl in systems], rotation=12, ha="right")
        ax.margins(y=0.16)

    ax_sat.set_ylabel("Throughput (katom-step / s)")
    ax_sat.set_title("1-GPU Saturated Throughput", fontweight="bold")
    ax_peak.set_ylabel("Throughput (katom-step / s)")
    ax_peak.set_title("Peak Aggregate Throughput", fontweight="bold")
    ax_cap.set_ylabel("Atoms (thousands)")
    ax_cap.set_title("1-GPU Max Completed Atoms", fontweight="bold")

    bar_handles = [
        mlines.Line2D([], [], color=m_colors[m], lw=7, label=m) for m in models
    ]

    fig.suptitle(
        f"{hw.machine_title} — Cross-System Model Performance & Memory Capacity",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=bar_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=len(bar_handles),
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    p3 = plots_dir / "03_general_model_summary_bars.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Plot 4: Faceted Strong Scaling Efficiency (%) — All Models Overlaid
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.3 * ncols, 4.3 * nrows), squeeze=False
    )
    axes_flat = axes.ravel()
    tier_lss = ["-", "--", "-.", ":"]
    tier_markers = ["o", "s", "^", "D", "v", "P"]

    for idx, (s_key, s_label) in enumerate(systems):
        ax = axes_flat[idx]
        ax.axhline(100.0, color="k", ls=":", lw=1.2, alpha=0.7)

        # Build strong-scaling rows per model
        strong_by_model: dict[str, dict[tuple[int, str], list[dict]]] = {}
        common_counts: dict[tuple[int, str], int] = defaultdict(int)
        for m_lbl in models:
            comp_m = [
                _to_run_record(r) for r in completed
                if r.system_key == s_key and r.model_label == m_lbl
            ]
            srows = al.build_strong_scaling(comp_m)
            grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
            for row in srows:
                grouped[(row["atoms"], row["rep_label"])].append(row)
            strong_by_model[m_lbl] = grouped
            for k, rows in grouped.items():
                if rows[0]["base_gpus"] == 1:
                    common_counts[k] += 1

        # Prefer sizes starting at 1 GPU & present in the most models
        candidates = sorted(
            common_counts.keys(),
            key=lambda k: (-common_counts[k], k[0]),
        )
        if not candidates:
            # Fallback to any multi-GPU strong-scaling series
            all_keys = {k for grp in strong_by_model.values() for k in grp}
            candidates = sorted(all_keys, key=lambda k: k[0])

        # Select up to 3 well-spaced tiers (small, medium, large)
        if len(candidates) > 3:
            # Filter to best-coverage candidates first
            max_cov = max(common_counts.values()) if common_counts else 0
            best_cands = sorted(
                [k for k in candidates if common_counts.get(k, 0) == max_cov],
                key=lambda k: k[0],
            )
            if len(best_cands) >= 3:
                chosen = [
                    best_cands[0],
                    best_cands[len(best_cands) // 2],
                    best_cands[-1],
                ]
            else:
                sorted_all = sorted(candidates, key=lambda k: k[0])
                chosen = [
                    sorted_all[0],
                    sorted_all[len(sorted_all) // 2],
                    sorted_all[-1],
                ]
        else:
            chosen = sorted(candidates, key=lambda k: k[0])

        sys_gpus = sorted(
            {r["gpus"] for grp in strong_by_model.values() for k in chosen for r in grp.get(k, [])}
        )
        for t_idx, key in enumerate(chosen):
            atoms, rep = key
            ls = tier_lss[t_idx % len(tier_lss)]
            mk = tier_markers[t_idx % len(tier_markers)]
            for m_lbl in models:
                rows = sorted(strong_by_model.get(m_lbl, {}).get(key, []), key=lambda x: x["gpus"])
                if not rows:
                    continue
                ax.plot(
                    [r["gpus"] for r in rows],
                    [r["efficiency_pct"] for r in rows],
                    color=m_colors[m_lbl],
                    ls=ls,
                    marker=mk,
                    lw=1.8,
                    ms=5,
                    alpha=0.92,
                    label=f"{m_lbl}: {rep} ({al._fmt_atoms_short(atoms)})",
                )

        if sys_gpus:
            al._configure_gpu_xaxis(ax, sys_gpus, gpus_per_node)
        ax.set_ylabel("Parallel Efficiency (%)")
        ax.set_ylim(0, 118)
        ax.set_title(s_label, fontweight="bold")
        ax.legend(loc="lower left", fontsize=7.4, framealpha=0.9, ncol=1)

    for ax in axes_flat[len(systems):]:
        ax.axis("off")

    fig.suptitle(
        f"{hw.machine_title} — Strong-Scaling Parallel Efficiency (All Models Overlaid)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    p4 = plots_dir / "04_general_strong_scaling.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # Plot 5: Faceted Weak Scaling Efficiency (%) — All Models Overlaid
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.3 * ncols, 4.3 * nrows), squeeze=False
    )
    axes_flat = axes.ravel()

    for idx, (s_key, s_label) in enumerate(systems):
        ax = axes_flat[idx]
        ax.axhline(100.0, color="k", ls=":", lw=1.2, alpha=0.7)

        weak_by_model: dict[str, dict[int, list[dict]]] = {}
        apg_cov: dict[int, int] = defaultdict(int)
        apg_base1: dict[int, int] = defaultdict(int)
        for m_lbl in models:
            comp_m = [
                _to_run_record(r) for r in completed
                if r.system_key == s_key and r.model_label == m_lbl
            ]
            wseries = al.build_weak_scaling(comp_m)
            weak_by_model[m_lbl] = wseries
            for apg, rows in wseries.items():
                apg_cov[apg] += 1
                if rows[0]["base_gpus"] == 1:
                    apg_base1[apg] += 1

        # Prefer apg with 1-GPU baseline and coverage across models
        cands = sorted(
            apg_cov.keys(),
            key=lambda a: (-(apg_base1.get(a, 0)), -apg_cov[a], a),
        )
        # Filter to base-1 series if any exist
        base1_cands = sorted(a for a in apg_cov if apg_base1.get(a, 0) > 0)
        pool = base1_cands if base1_cands else sorted(apg_cov.keys())
        if len(pool) > 3:
            max_c = max(apg_cov[a] for a in pool)
            best_pool = sorted(a for a in pool if apg_cov[a] == max_c)
            if len(best_pool) >= 3:
                chosen_apg = [best_pool[0], best_pool[len(best_pool) // 2], best_pool[-1]]
            else:
                chosen_apg = [pool[0], pool[len(pool) // 2], pool[-1]]
        else:
            chosen_apg = pool

        sys_gpus = sorted(
            {r["gpus"] for wm in weak_by_model.values() for a in chosen_apg for r in wm.get(a, [])}
        )
        for t_idx, apg in enumerate(chosen_apg):
            ls = tier_lss[t_idx % len(tier_lss)]
            mk = tier_markers[t_idx % len(tier_markers)]
            for m_lbl in models:
                rows = weak_by_model.get(m_lbl, {}).get(apg, [])
                if not rows:
                    continue
                ax.plot(
                    [r["gpus"] for r in rows],
                    [r["weak_eff_pct"] for r in rows],
                    color=m_colors[m_lbl],
                    ls=ls,
                    marker=mk,
                    lw=1.8,
                    ms=5,
                    alpha=0.92,
                    label=f"{m_lbl}: {al._fmt_atoms_short(apg)}/GPU",
                )

        if sys_gpus:
            al._configure_gpu_xaxis(ax, sys_gpus, gpus_per_node)
        ax.set_ylabel("Weak-Scaling Efficiency (%)")
        ax.set_ylim(0, 120)
        ax.set_title(s_label, fontweight="bold")
        if chosen_apg:
            ax.legend(loc="lower left", fontsize=7.4, framealpha=0.9, ncol=1)
        else:
            ax.text(
                0.5, 0.5, "No multi-GPU weak-scaling series",
                ha="center", va="center", transform=ax.transAxes,
            )

    for ax in axes_flat[len(systems):]:
        ax.axis("off")

    fig.suptitle(
        f"{hw.machine_title} — Weak-Scaling Efficiency (Constant Atoms / GPU, All Models)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    p5 = plots_dir / "05_general_weak_scaling.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # ------------------------------------------------------------------
    # Per-System Detail Plots (one figure per model): Speed vs Atoms & Saturation
    # ------------------------------------------------------------------
    g_markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    for s_key, s_label in systems:
        sys_comp = [r for r in completed if r.system_key == s_key]
        sys_models = [m for m in models if any(r.model_label == m for r in sys_comp)]
        for m_lbl in sys_models:
            m_comp = [r for r in sys_comp if r.model_label == m_lbl]
            m_gpus = sorted({r.gpus for r in m_comp})
            if not m_comp:
                continue
            g_colors = al._gpu_colors(m_gpus)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
            for g_idx, g in enumerate(m_gpus):
                sub = sorted(
                    [r for r in m_comp if r.gpus == g],
                    key=lambda x: x.atoms,
                )
                if not sub:
                    continue
                mk = g_markers[g_idx % len(g_markers)]
                col = g_colors[g]
                lbl = al._format_gpu_label(g, gpus_per_node)
                ax1.plot(
                    [r.atoms for r in sub],
                    [r.msteps_per_day for r in sub],
                    color=col,
                    ls="-",
                    marker=mk,
                    lw=1.9,
                    ms=5.0,
                    alpha=0.92,
                    label=lbl,
                )
                ax2.plot(
                    [r.atoms_per_gpu for r in sub],
                    [r.katom_step_per_s_per_gpu for r in sub],
                    color=col,
                    ls="-",
                    marker=mk,
                    lw=1.9,
                    ms=5.0,
                    alpha=0.92,
                    label=lbl,
                )

            ax1.set_xscale("log")
            ax1.set_yscale("log")
            ax1.set_xlabel("Number of Atoms")
            ax1.set_ylabel("Simulation Speed (million steps / day)")
            ax1.set_title("Speed vs. System Size", fontweight="bold")
            ax1.xaxis.set_major_formatter(mticker.FuncFormatter(al._fmt_atoms_short))

            ax2.set_xscale("log")
            ax2.set_xlabel("Atoms / GPU")
            ax2.set_ylabel("Per-GPU Throughput (katom-step / s / GPU)")
            ax2.set_title("Per-GPU Throughput Saturation", fontweight="bold")
            ax2.xaxis.set_major_formatter(mticker.FuncFormatter(al._fmt_atoms_short))

            det_handles = [
                mlines.Line2D(
                    [], [], color=g_colors[g], marker=g_markers[g_idx % len(g_markers)],
                    ls="-", lw=1.9, ms=5.5, label=al._format_gpu_label(g, gpus_per_node),
                )
                for g_idx, g in enumerate(m_gpus)
            ]

            fig.suptitle(
                f"{hw.machine_title} — {s_label} ({m_lbl}): Multi-GPU Scaling & Per-GPU Saturation",
                fontsize=12.5,
                fontweight="bold",
                y=0.985,
            )
            fig.legend(
                handles=det_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.935),
                ncol=min(len(det_handles), 6),
                frameon=True,
                framealpha=0.95,
            )
            fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
            ps = plots_dir / f"sys_{s_key}_{_slugify(m_lbl)}.png"
            fig.savefig(ps, bbox_inches="tight")
            plt.close(fig)
            saved.append(ps)

    return saved


def _build_report_lines(
    hw: HardwareProfile,
    gpus_per_node: int,
    records: list[EnrichedRecord],
    series_stats: list[dict],
    comp_rows: list[dict],
    plot_paths: list[Path],
    out_dir: Path,
    for_quarto: bool,
    scripts_bundle: dict[str, list[dict]] | None = None,
) -> list[str]:
    systems = ordered_systems(records)
    models = ordered_models(records)
    completed = [r for r in records if r.status == "completed"]
    other_runs = [r for r in records if r.status != "completed"]
    all_gpus = sorted({r.gpus for r in completed})
    run_dirs = sorted({r.run_dir for r in records})

    lmp_vers = sorted({r.lammps_version for r in records if r.lammps_version})
    kk_vers = sorted({r.kokkos_version for r in records if r.kokkos_version})
    cutoffs = sorted({r.cutoff for r in records if r.cutoff is not None})
    omp_threads = sorted({r.omp_threads for r in completed if r.omp_threads > 0})

    lines: list[str] = []
    if for_quarto:
        lines.extend(
            [
                "---",
                f'title: "{hw.machine_title} — LAMMPS + Symmetrix MACE Benchmark Report"',
                'subtitle: "Comprehensive Cross-System & Multi-Model GPU Scalability Analysis"',
                "date: today",
                "format:",
                "  typst:",
                "    toc: true",
                "    toc-depth: 2",
                '    section-numbering: "1.1"',
                "    papersize: a4",
                "    margin:",
                "      x: 1.4cm",
                "      y: 1.7cm",
                "    fontsize: 9.5pt",
                "---",
                "",
                "```{=typst}",
                "#show table: set text(size: 7.5pt)",
                "#set table(inset: (x: 4pt, y: 3.5pt), stroke: (x: none, y: 0.4pt + luma(200)))",
                "```",
                "",
            ]
        )
    else:
        lines.append(
            f"# {hw.machine_title} — LAMMPS + Symmetrix MACE Comprehensive Benchmark Report\n"
        )

    # ------------------------------------------------------------------
    # Section 1: Summary
    # ------------------------------------------------------------------
    lines.append("## Summary\n")
    lines.append(
        f"- **Scope discovered:** **{len(run_dirs)}** benchmark run suites across "
        f"**{len(systems)}** material systems ({', '.join(sl for _, sl in systems)}) and "
        f"**{len(models)}** model variants ({', '.join(models)})."
    )
    lines.append(
        f"- **Total configurations parsed:** {len(records)} deduplicated runs "
        f"({len(completed)} completed production runs"
        + (f", {len(other_runs)} partial/incomplete" if other_runs else "")
        + ")."
    )
    lines.append(
        f"- **GPU topology tested:** {gpus_per_node} GPUs/node "
        f"(GPU counts: {', '.join(al._format_gpu_short(g, gpus_per_node) for g in all_gpus)}; "
        f"{', '.join(str(t) for t in omp_threads) or '?'} OpenMP threads/GPU, 1 MPI rank/GPU)."
    )
    mods_md = _format_modules_summary(hw, as_html=False)
    if mods_md:
        lines.append(f"- **Modules used:** {mods_md}.")
    if completed:
        best = max(completed, key=lambda r: r.katom_step_per_s or 0.0)
        lines.append(
            f"- **Overall peak aggregate throughput:** **{best.katom_step_per_s:,.1f} katom-step/s** "
            f"({best.msteps_per_day:.3f} million steps/day) on **{best.system_label}** with **{best.model_label}** "
            f"(`{best.rep_label}`, {best.atoms:,} atoms, {al._format_gpu_label(best.gpus, gpus_per_node)})."
        )

    # Cross-model speedup highlights
    ratios_by_sys: dict[str, list[float]] = defaultdict(list)
    comp_pairs: set[tuple[str, str]] = set()
    for row in comp_rows:
        if row["speedup_vs_model"] is not None and row["atoms"] >= 4000:
            ratios_by_sys[row["system_label"]].append(row["speedup_vs_model"])
        if row["speedup_vs_model"] is not None:
            comp_pairs.add((row["baseline_model"], row["model_label"]))
    comp_desc = (
        f"{next(iter(comp_pairs))[0]} vs. {' / '.join(sorted({m for _, m in comp_pairs}))}"
        if comp_pairs
        else "Baseline vs. Compared"
    )
    if ratios_by_sys:
        all_ratios = [v for vals in ratios_by_sys.values() for v in vals]
        per_sys_str = "; ".join(
            f"{sl}: {min(vals):.2f}x–{max(vals):.2f}x"
            for sl, vals in ratios_by_sys.items()
        )
        lines.append(
            f"- **Model speedup (`{comp_desc}` for >=4k atoms):** "
            f"overall **{min(all_ratios):.2f}x–{max(all_ratios):.2f}x** faster ({per_sys_str})."
        )

    # Neighbor-density stratification note
    neigh_summary = []
    for sk, sl in systems:
        vals = [st["ave_neighs"] for st in series_stats if st["system_key"] == sk and st["ave_neighs"]]
        if vals:
            neigh_summary.append(f"{sl} (~{sum(vals)/len(vals):.0f} neighs/atom)")
    if neigh_summary:
        lines.append(
            f"- **Neighbor-density impact (6.5 A cutoff):** {', '.join(neigh_summary)} — "
            f"denser neighbor lists directly govern per-atom cost and throughput saturation."
        )

    multi_node = [r for r in completed if r.gpus > gpus_per_node]
    if multi_node:
        mn_best = max(multi_node, key=lambda r: r.katom_step_per_s or 0.0)
        lines.append(
            f"- **Multi-node scaling observed:** up to **{al._format_gpu_label(mn_best.gpus, gpus_per_node)}** "
            f"on {mn_best.system_label} ({mn_best.model_label}), reaching {mn_best.katom_step_per_s:,.1f} katom-step/s "
            f"at {mn_best.atoms:,} atoms."
        )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 2: Node Hardware & Software Profile
    # ------------------------------------------------------------------
    lines.append("## Node Hardware & Software Profile\n")
    if hw.hardware_info_path:
        src_note = f"`{Path(hw.hardware_info_path).name}`"
        if hw.captured_at:
            src_note += f" (captured {hw.captured_at})"
        lines.append(f"Inferred from {src_note}" + (f" and `{Path(hw.machine_env_path).name}`." if hw.machine_env_path else ".") + "\n")
    else:
        lines.append(
            "_No `hardware.info` file was found in the machine directory; topology below is inferred from machine profile and benchmark logs._\n"
        )

    lines.append("| Component | Specification |")
    lines.append("|---|---|")
    lines.append(f"| Machine | {hw.machine_title} (`{hw.machine_key}`) |")
    if hw.gpu_model or hw.gpu_count:
        gpu_desc = f"{hw.gpu_count or '?'}x {hw.gpu_model or hw.gpu_label_env or 'GPU'}"
        if hw.gpu_memory_mib:
            gpu_desc += f" ({hw.gpu_memory_mib:,} MiB / {hw.gpu_memory_mib/1024:.1f} GiB per GPU)"
        if hw.gpu_tdp_w:
            gpu_desc += f", {hw.gpu_tdp_w} W TDP"
        lines.append(f"| GPUs per Node | {gpu_desc} |")
    else:
        lines.append(f"| GPUs per Node | {gpus_per_node} ({hw.gpu_label_env or 'unknown model'}) |")
    if hw.driver_version or hw.cuda_version:
        lines.append(f"| NVIDIA Driver / CUDA | Driver {hw.driver_version or '?'} / CUDA {hw.cuda_version or '?'} |")
    if hw.cpu_model:
        topo = ""
        if hw.cpu_sockets and hw.cores_per_socket:
            phys = hw.cpu_sockets * hw.cores_per_socket
            topo = f" ({hw.cpu_sockets} sockets x {hw.cores_per_socket} cores = {phys} physical cores"
            if hw.total_cpus:
                topo += f", {hw.total_cpus} logical CPUs"
            topo += ")"
        mhz = f" @ up to {hw.cpu_max_mhz/1000:.2f} GHz" if hw.cpu_max_mhz else ""
        lines.append(f"| CPU | {hw.cpu_model}{topo}{mhz} |")
    if hw.l3_cache or hw.l2_cache:
        lines.append(
            f"| CPU Caches | L1d: {hw.l1d_cache or '?'} | L1i: {hw.l1i_cache or '?'} | "
            f"L2: {hw.l2_cache or '?'} | L3: {hw.l3_cache or '?'} |"
        )
    if hw.numa_nodes:
        numa_detail = f"{hw.numa_nodes} NUMA domains"
        if hw.numa_map:
            compact = "; ".join(
                re.sub(r"\s+", " ", n.replace("NUMA ", "").replace(" CPU(s):", ":"))
                for n in hw.numa_map
            )
            numa_detail += f" ({compact})"
        lines.append(f"| NUMA Topology | {numa_detail} |")
    if hw.kokkos_arch or hw.cuda_arch:
        lines.append(f"| Kokkos / CUDA Arch | `{hw.kokkos_arch or '?'}` (`sm_{hw.cuda_arch or '?'}`) |")
    if hw.software_stack or hw.mpi_launcher:
        stack_str = ", ".join(f"`{s}`" for s in hw.software_stack) if hw.software_stack else "—"
        lines.append(f"| Runtime / MPI | Launcher: `{hw.mpi_launcher or '?'}`; modules: {stack_str} |")
    if lmp_vers or kk_vers:
        lines.append(
            f"| Simulation Stack | LAMMPS ({', '.join(lmp_vers) or '?'}) + Kokkos ({', '.join(kk_vers) or '?'}) + Symmetrix MACE (cutoff {', '.join(f'{c} A' for c in cutoffs) or '6.5 A'}) |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 3: Cross-System & Cross-Model Overview
    # ------------------------------------------------------------------
    if for_quarto:
        lines.extend(["```{=typst}", "#pagebreak()", "```", ""])
    lines.append("## Cross-System & Cross-Model Overview\n")

    lines.append("### Master Benchmark Matrix\n")
    lines.append(
        "| System | Model | Neighs/Atom | Completed / Total | GPUs Tested | 1G Sat. (katom-step/s) | 1G Max Atoms | Peak Throughput | Overall Max Atoms |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|")
    for st in series_stats:
        gpus_str = ", ".join(str(g) for g in st["gpu_counts"])
        sat_str = f"{st['g1_sat_katom_s']:,.1f}" if st["g1_sat_katom_s"] else "—"
        g1_max_str = f"{st['g1_max_atoms']:,} (`{st['g1_max_rep']}`)" if st["g1_max_atoms"] else "—"
        peak_str = (
            f"{st['peak_katom_s']:,.1f} ({st['peak_gpus']}G)"
            if st["peak_katom_s"]
            else "—"
        )
        all_max_str = (
            f"{st['all_max_atoms']:,} (`{st['all_max_rep']}`, {st['all_max_gpus']}G)"
            if st["all_max_atoms"]
            else "—"
        )
        neigh_str = f"{st['ave_neighs']:.1f}" if st["ave_neighs"] else "—"
        lines.append(
            f"| {st['system_label']} | {st['model_label']} | {neigh_str} | "
            f"{st['completed']} / {st['total']} | {gpus_str} | "
            f"{sat_str} | {g1_max_str} | {peak_str} | {all_max_str} |"
        )
    lines.append("")

    if ratios_by_sys:
        lines.append(f"### Cross-Model Speedup Summary (`{comp_desc}`)\n")
        lines.append("| System | Baseline vs. Model | Matched Pairs | Speedup Range (1k–2k atoms) | Speedup Range (>=4k atoms) | Median Speedup (>=4k atoms) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for sk, sl in systems:
            pair_keys = sorted({
                (row["baseline_model"], row["model_label"])
                for row in comp_rows
                if row["system_key"] == sk and row["speedup_vs_model"] is not None
            })
            for base_m, cmp_m in pair_keys:
                small_r = [
                    row["speedup_vs_model"] for row in comp_rows
                    if row["system_key"] == sk and row["baseline_model"] == base_m and row["model_label"] == cmp_m
                    and row["speedup_vs_model"] is not None and row["atoms"] < 4000
                ]
                large_r = sorted(
                    row["speedup_vs_model"] for row in comp_rows
                    if row["system_key"] == sk and row["baseline_model"] == base_m and row["model_label"] == cmp_m
                    and row["speedup_vs_model"] is not None and row["atoms"] >= 4000
                )
                matched_n = len(small_r) + len(large_r)
                if matched_n == 0:
                    continue
                small_s = f"{min(small_r):.2f}x–{max(small_r):.2f}x" if small_r else "—"
                large_s = f"{min(large_r):.2f}x–{max(large_r):.2f}x" if large_r else "—"
                med_s = f"{large_r[len(large_r)//2]:.2f}x" if large_r else "—"
                lines.append(f"| {sl} | `{base_m}` vs. `{cmp_m}` | {matched_n} | {small_s} | {large_s} | {med_s} |")
        lines.append("")

    # Embed general figures
    general_captions = {
        "01_general_speed_vs_atoms.png": (
            "fig-gen-speed",
            f"Simulation speed (million steps/day) versus system size across all discovered systems on {hw.machine_title}, overlaying all models and key GPU counts.",
        ),
        "02_general_throughput_vs_atoms.png": (
            "fig-gen-throughput",
            "Aggregate throughput (katom-step/s) across all systems and models on the same axes for 1 GPU (left) and 1 node (right), illustrating GPU saturation and neighbor-density stratification.",
        ),
        "03_general_model_summary_bars.png": (
            "fig-gen-bars",
            "Side-by-side comparison of 1-GPU saturated throughput, peak aggregate throughput, and 1-GPU maximum completed atom count.",
        ),
        "04_general_strong_scaling.png": (
            "fig-gen-strong",
            "Strong-scaling parallel efficiency (%) versus GPU count per system with all models overlaid across representative small, medium, and large system sizes.",
        ),
        "05_general_weak_scaling.png": (
            "fig-gen-weak",
            "Weak-scaling efficiency (%) at constant atoms per GPU versus GPU count with all models overlaid.",
        ),
    }

    lines.append("### General Multi-Model Comparison Figures\n")
    for p in plot_paths:
        if p.name not in general_captions:
            continue
        fig_id, cap = general_captions[p.name]
        rel = os.path.relpath(p, out_dir)
        if for_quarto:
            lines.append(f"![{cap}]({rel}){{#{fig_id} width=100%}}\n")
        else:
            lines.append(f"![{cap}]({rel})\n")

    # ------------------------------------------------------------------
    # Section 4: Per-System Detailed Analysis
    # ------------------------------------------------------------------
    if for_quarto:
        lines.extend(["```{=typst}", "#pagebreak()", "```", ""])
    lines.append("## Per-System Detailed Analysis\n")

    for s_idx, (s_key, s_label) in enumerate(systems):
        if for_quarto and s_idx > 0:
            lines.extend(["```{=typst}", "#pagebreak()", "```", ""])
        lines.append(f"### {s_label}\n")
        sys_models = [
            st for st in series_stats if st["system_key"] == s_key
        ]
        for st in sys_models:
            sat_t = f"{st['g1_sat_katom_s']:,.1f} katom-step/s" if st["g1_sat_katom_s"] else "—"
            lines.append(
                f"- **{st['model_label']}** (`{st['run_dir']}`): "
                f"{st['completed']}/{st['total']} completed; "
                f"1G sat = {sat_t}; peak = {st['peak_katom_s']:,.1f} katom-step/s "
                f"({st['peak_msteps_d']:.3f} million steps/day, `{st['peak_rep']}` @ {st['peak_gpus']}G)."
            )
        lines.append("")

        for st in sys_models:
            m_slug = _slugify(st["model_label"])
            detail_plot = next(
                (p for p in plot_paths if p.name == f"sys_{s_key}_{m_slug}.png"),
                None,
            )
            if detail_plot is not None:
                rel = os.path.relpath(detail_plot, out_dir)
                cap = f"{s_label} ({st['model_label']}): simulation speed (left) and per-GPU throughput saturation (right) across GPU counts."
                if for_quarto:
                    lines.append(f"![{cap}]({rel}){{#fig-sys-{s_key}-{m_slug} width=100%}}\n")
                else:
                    lines.append(f"![{cap}]({rel})\n")

        # Side-by-side matched benchmark checkpoints across models & GPU counts
        sys_recs = [r for r in records if r.system_key == s_key]
        sys_m_labels = [st["model_label"] for st in sys_models]
        sys_gpus = sorted({r.gpus for r in sys_recs if r.status == "completed"})

        # Pick ~8 representative grid sizes (min, 2x2x4/small, medium, 1G max of smaller model, 1G max of larger model, overall max)
        by_grid: dict[tuple[int, str], dict[tuple[str, int], EnrichedRecord]] = defaultdict(dict)
        for r in sys_recs:
            if r.atoms <= 0:
                continue
            by_grid[(r.atoms, r.rep_label)][(r.model_label, r.gpus)] = r

        sorted_grids = sorted(by_grid.keys())
        if len(sorted_grids) > 10:
            idxs = sorted({
                0,
                1,
                min(2, len(sorted_grids) - 1),
                len(sorted_grids) // 4,
                len(sorted_grids) // 2,
                (3 * len(sorted_grids)) // 4,
                len(sorted_grids) - 2,
                len(sorted_grids) - 1,
            })
            # Ensure 2x2x4 is included
            extra_idxs = {
                i for i, (_a, rep) in enumerate(sorted_grids)
                if rep == "2x2x4"
            }
            chosen_grids = [sorted_grids[i] for i in sorted(set(idxs) | extra_idxs)][:12]
        else:
            chosen_grids = sorted_grids

        # Show 1G and single-node max (plus multi-node max if present)
        tbl_gpus = [g for g in [1, max((g for g in sys_gpus if g <= gpus_per_node), default=1)] if g in sys_gpus]
        for g in sys_gpus:
            if g > gpus_per_node and g not in tbl_gpus:
                tbl_gpus.append(g)
        tbl_gpus = list(dict.fromkeys(tbl_gpus))

        cols_hdr = []
        for m_lbl in sys_m_labels:
            short_m = m_lbl.replace("MACE-", "")
            for g in tbl_gpus:
                cols_hdr.append(f"{short_m} {g}G (Msteps/d)")
        lines.append("#### Representative Performance Checkpoints\n")
        lines.append("| Grid | Atoms | " + " | ".join(cols_hdr) + " |")
        lines.append("|---|---:|" + "---:|" * len(cols_hdr))
        for atoms, rep in chosen_grids:
            cells = []
            gmap = by_grid[(atoms, rep)]
            for m_lbl in sys_m_labels:
                for g in tbl_gpus:
                    rec = gmap.get((m_lbl, g))
                    if rec is None:
                        cells.append("—")
                    elif rec.status == "completed" and rec.msteps_per_day is not None:
                        cells.append(f"{rec.msteps_per_day:.3f}")
                    else:
                        cells.append(rec.status)
            lines.append(f"| {rep} | {atoms:,} | " + " | ".join(cells) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # Section 5: Build & Run Scripts
    # ------------------------------------------------------------------
    if scripts_bundle and any(scripts_bundle.values()):
        if for_quarto:
            lines.extend(
                [
                    "```{=typst}",
                    "#pagebreak()",
                    "#show raw.where(block: true): set text(size: 7pt)",
                    "```",
                    "",
                ]
            )
        lines.append("## Build & Run Scripts\n")

        def _append_code_block(item: dict) -> None:
            fence = "````" if "```" in item["content"] else "```"
            lines.append(f"#### `{item['rel_path']}`\n")
            lines.append(f"{fence}{item['lang']}")
            lines.append(item["content"])
            lines.append(f"{fence}\n")

        if scripts_bundle.get("build"):
            lines.append("### Build Scripts\n")
            for item in scripts_bundle["build"]:
                _append_code_block(item)

        if scripts_bundle.get("launcher"):
            lines.append("### Machine Profile & Shared Launcher\n")
            for item in scripts_bundle["launcher"]:
                _append_code_block(item)

        if scripts_bundle.get("runs"):
            lines.append("### Run Scripts & LAMMPS Inputs\n")
            seen_suites: list[str] = []
            by_suite: dict[str, list[dict]] = defaultdict(list)
            for item in scripts_bundle["runs"]:
                st = item.get("suite", "runs")
                if st not in by_suite:
                    seen_suites.append(st)
                by_suite[st].append(item)
            for st in seen_suites:
                lines.append(f"#### Suite `{st}`\n")
                for item in by_suite[st]:
                    fence = "````" if "```" in item["content"] else "```"
                    lines.append(f"**`{item['rel_path']}`**\n")
                    lines.append(f"{fence}{item['lang']}")
                    lines.append(item["content"])
                    lines.append(f"{fence}\n")

    # ------------------------------------------------------------------
    # Appendix: Complete Raw Benchmark Data
    # ------------------------------------------------------------------
    if for_quarto:
        lines.extend(
            [
                "```{=typst}",
                "#pagebreak()",
                "#show table: set text(size: 6.8pt)",
                "#set table(inset: (x: 3pt, y: 2.8pt))",
                "```",
                "",
            ]
        )
    lines.append("## Appendix: Complete Raw Benchmark Data\n")

    for s_key, s_label in systems:
        for m_lbl in models:
            raw_sub = sorted(
                [r for r in records if r.system_key == s_key and r.model_label == m_lbl],
                key=lambda r: (r.atoms, r.rep_label, r.gpus),
            )
            if not raw_sub:
                continue
            lines.append(f"### {s_label} — {m_lbl}\n")
            lines.append(
                "| Grid | Atoms | GPUs | Nodes | Status | Loop (s) | Steps/s | ms/step | Msteps/day | katom-step/s | katom-s/GPU | Mem (MB) | Wall |"
            )
            lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in raw_sub:
                lines.append(
                    f"| `{r.rep_label}` | {r.atoms:,} | {r.gpus} | {r.nodes} | {r.status} | "
                    f"{al.fmt_opt(r.loop_time_s, '.2f')} | {al.fmt_opt(r.timesteps_per_s, '.2f')} | "
                    f"{al.fmt_opt(r.ms_per_step, '.3f')} | "
                    f"{al.fmt_opt(r.msteps_per_day, '.3f')} | {al.fmt_opt(r.katom_step_per_s, '.1f')} | "
                    f"{al.fmt_opt(r.katom_step_per_s_per_gpu, '.1f')} | {al.fmt_opt(r.mem_mb_per_rank, '.1f')} | "
                    f"{r.wall_time or '—'} |"
                )
            lines.append("")

    return lines


def _build_html_payload(
    hw: HardwareProfile,
    gpus_per_node: int,
    records: list[EnrichedRecord],
    series_stats: list[dict],
) -> dict:
    systems = ordered_systems(records)
    models = ordered_models(records)
    completed = [r for r in records if r.status == "completed"]
    all_gpus = sorted({r.gpus for r in completed})

    sys_entries = [
        {
            "key": sk,
            "label": sl,
            "color": get_system_color(sk, systems),
        }
        for sk, sl in systems
    ]

    model_palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    model_entries = []
    for i, m_lbl in enumerate(models):
        mst = get_model_style(m_lbl, models)
        fam = next((r.model_family for r in records if r.model_label == m_lbl), m_lbl)
        model_entries.append(
            {
                "label": m_lbl,
                "slug": _slugify(m_lbl),
                "family": fam,
                "color": model_palette[i % len(model_palette)],
                "ls": mst["ls"],
                "marker": mst["marker"],
            }
        )

    runs_payload = [
        {
            "system_key": r.system_key,
            "system_label": r.system_label,
            "model_label": r.model_label,
            "model_family": r.model_family,
            "run_dir": r.run_dir,
            "rep_label": r.rep_label,
            "atoms": r.atoms,
            "atoms_per_gpu": round(r.atoms_per_gpu, 2),
            "gpus": r.gpus,
            "nodes": r.nodes,
            "status": r.status,
            "timesteps_per_s": r.timesteps_per_s,
            "ms_per_step": r.ms_per_step,
            "msteps_per_day": r.msteps_per_day,
            "katom_step_per_s": r.katom_step_per_s,
            "katom_step_per_s_per_gpu": r.katom_step_per_s_per_gpu,
            "loop_time_s": r.loop_time_s,
            "mem_mb_per_rank": r.mem_mb_per_rank,
            "ave_neighs": r.ave_neighs,
            "wall_time": r.wall_time,
            "filename": r.filename,
            "error_msg": r.error_msg,
        }
        for r in records
    ]

    strong_payload: dict[str, dict[str, list[dict]]] = {}
    weak_payload: dict[str, dict[str, dict[str, list[dict]]]] = {}
    for sk, _ in systems:
        strong_payload[sk] = {}
        weak_payload[sk] = {}
        for m_lbl in models:
            comp_m = [
                _to_run_record(r)
                for r in completed
                if r.system_key == sk and r.model_label == m_lbl
            ]
            if not comp_m:
                continue
            srows = al.build_strong_scaling(comp_m)
            if srows:
                clean_srows = []
                for sr in srows:
                    d = {k: v for k, v in sr.items() if k not in ("pair_pct", "comm_pct", "ns_per_day")}
                    d["msteps_per_day"] = sr.get("ns_per_day")
                    d["ms_per_step"] = (86.4 / d["msteps_per_day"]) if d["msteps_per_day"] and d["msteps_per_day"] > 0 else None
                    clean_srows.append(d)
                strong_payload[sk][m_lbl] = clean_srows
            wseries = al.build_weak_scaling(comp_m)
            if wseries:
                clean_w = {}
                for k, wrows in wseries.items():
                    clean_wrows = []
                    for wr in wrows:
                        d = {wk: wv for wk, wv in wr.items() if wk not in ("pair_pct", "comm_pct", "ns_per_day")}
                        d["msteps_per_day"] = wr.get("ns_per_day")
                        d["ms_per_step"] = (86.4 / d["msteps_per_day"]) if d["msteps_per_day"] and d["msteps_per_day"] > 0 else None
                        clean_wrows.append(d)
                    clean_w[str(k)] = clean_wrows
                weak_payload[sk][m_lbl] = clean_w

    gpu_spec = (
        f"{hw.gpu_count or gpus_per_node}x {hw.gpu_model}"
        if hw.gpu_model
        else f"{gpus_per_node} GPUs/node ({hw.gpu_label_env or 'GPU'})"
    )

    return {
        "machine": {
            "title": hw.machine_title,
            "key": hw.machine_key,
            "gpus_per_node": gpus_per_node,
            "gpu_spec": gpu_spec,
            "hardware_info_path": hw.hardware_info_path,
            "captured_at": hw.captured_at,
            "build_modules": hw.build_modules,
            "run_modules": hw.run_modules,
        },
        "systems": sys_entries,
        "models": model_entries,
        "gpu_counts": all_gpus,
        "series_stats": series_stats,
        "runs": runs_payload,
        "strong": strong_payload,
        "weak": weak_payload,
    }


def write_interactive_html(
    hw: HardwareProfile,
    gpus_per_node: int,
    records: list[EnrichedRecord],
    series_stats: list[dict],
    comp_rows: list[dict],
    plot_paths: list[Path],
    out_dir: Path,
    offline_charts: bool = False,
    out_path: Path | None = None,
    back_href: str | None = None,
    scripts_bundle: dict[str, list[dict]] | None = None,
) -> Path:
    """Generate a self-contained interactive HTML report using Vega-Lite v5 (Altair engine)
    with a zero-dependency interactive SVG + hover-tooltip fallback for offline use."""
    systems = ordered_systems(records)
    models = ordered_models(records)
    completed = [r for r in records if r.status == "completed"]
    other_runs = [r for r in records if r.status != "completed"]
    all_gpus = sorted({r.gpus for r in completed})
    run_dirs = sorted({r.run_dir for r in records})

    lmp_vers = sorted({r.lammps_version for r in records if r.lammps_version})
    kk_vers = sorted({r.kokkos_version for r in records if r.kokkos_version})
    cutoffs = sorted({r.cutoff for r in records if r.cutoff is not None})
    omp_threads = sorted({r.omp_threads for r in completed if r.omp_threads > 0})

    best = max(completed, key=lambda r: r.katom_step_per_s or 0.0) if completed else None
    ratios_by_sys: dict[str, list[float]] = defaultdict(list)
    comp_pairs: set[tuple[str, str]] = set()
    for row in comp_rows:
        if row["speedup_vs_model"] is not None and row["atoms"] >= 4000:
            ratios_by_sys[row["system_label"]].append(row["speedup_vs_model"])
        if row["speedup_vs_model"] is not None:
            comp_pairs.add((row["baseline_model"], row["model_label"]))
    comp_desc = (
        f"{next(iter(comp_pairs))[0]} vs. {' / '.join(sorted({m for _, m in comp_pairs}))}"
        if comp_pairs
        else "Baseline vs. Compared"
    )
    all_ratios = [v for vals in ratios_by_sys.values() for v in vals]

    payload = _build_html_payload(
        hw, gpus_per_node, records, series_stats
    )
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    if offline_charts:
        bootstrap_css_tag = "<!-- Offline Bootstrap-themed CSS variables enabled -->"
        vega_script_tags = "<!-- Offline interactive SVG charts enabled -->"
    else:
        bootstrap_css_tag = (
            '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" '
            'crossorigin="anonymous" />'
        )
        vega_script_tags = (
            '<script src="https://cdn.jsdelivr.net/npm/vega@5"></script>\n'
            '  <script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>\n'
            '  <script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>'
        )

    esc = html.escape

    # KPI cards
    gpu_spec_val = (
        f"{hw.gpu_count or gpus_per_node}x {hw.gpu_model}"
        if hw.gpu_model
        else f"{gpus_per_node} GPUs/node ({hw.gpu_label_env or 'GPU'})"
    )
    gpu_spec_sub = (
        f"{hw.gpu_memory_mib / 1024:.1f} GiB HBM, {hw.gpu_tdp_w} W TDP"
        if hw.gpu_memory_mib and hw.gpu_tdp_w
        else (f"CUDA {hw.cuda_version}" if hw.cuda_version else "Topology from profile")
    )
    peak_val = f"{best.katom_step_per_s:,.1f} katom-step/s" if best and best.katom_step_per_s else "—"
    peak_sub = (
        f"{best.system_label} | {best.model_label} ({best.rep_label} @ {best.gpus}G)"
        if best
        else "No completed runs"
    )
    if all_ratios:
        speedup_val = f"{min(all_ratios):.2f}x – {max(all_ratios):.2f}x"
        speedup_sub = f"{comp_desc} (>=4k atoms)"
    else:
        speedup_val = f"{len(models)} model" + ("s" if len(models) != 1 else "")
        speedup_sub = ", ".join(models)

    # Hardware table rows
    hw_rows: list[tuple[str, str]] = [
        ("Machine", f"{hw.machine_title} ({hw.machine_key})"),
        ("GPUs per Node", gpu_spec_val + (f" ({hw.gpu_memory_mib:,} MiB / {hw.gpu_memory_mib/1024:.1f} GiB, {hw.gpu_tdp_w} W TDP)" if hw.gpu_memory_mib else "")),
    ]
    if hw.driver_version or hw.cuda_version:
        hw_rows.append(("NVIDIA Driver / CUDA", f"Driver {hw.driver_version or '?'} / CUDA {hw.cuda_version or '?'}"))
    if hw.cpu_model:
        topo = ""
        if hw.cpu_sockets and hw.cores_per_socket:
            phys = hw.cpu_sockets * hw.cores_per_socket
            topo = f" ({hw.cpu_sockets} sockets x {hw.cores_per_socket} cores = {phys} physical cores"
            if hw.total_cpus:
                topo += f", {hw.total_cpus} logical CPUs"
            topo += ")"
        mhz = f" @ up to {hw.cpu_max_mhz/1000:.2f} GHz" if hw.cpu_max_mhz else ""
        hw_rows.append(("CPU", f"{hw.cpu_model}{topo}{mhz}"))
    if hw.l3_cache or hw.l2_cache:
        hw_rows.append(("CPU Caches", f"L1d: {hw.l1d_cache or '?'} | L1i: {hw.l1i_cache or '?'} | L2: {hw.l2_cache or '?'} | L3: {hw.l3_cache or '?'}"))
    if hw.numa_nodes:
        numa_detail = f"{hw.numa_nodes} NUMA domains"
        if hw.numa_map:
            compact = "; ".join(
                re.sub(r"\s+", " ", n.replace("NUMA ", "").replace(" CPU(s):", ":"))
                for n in hw.numa_map
            )
            numa_detail += f" ({compact})"
        hw_rows.append(("NUMA Topology", numa_detail))
    if hw.kokkos_arch or hw.cuda_arch:
        hw_rows.append(("Kokkos / CUDA Arch", f"{hw.kokkos_arch or '?'} (sm_{hw.cuda_arch or '?'})"))
    if hw.software_stack or hw.mpi_launcher:
        stack_str = ", ".join(hw.software_stack) if hw.software_stack else "—"
        hw_rows.append(("Runtime / MPI", f"Launcher: {hw.mpi_launcher or '?'}; modules: {stack_str}"))
    if lmp_vers or kk_vers:
        hw_rows.append(("Simulation Stack", f"LAMMPS ({', '.join(lmp_vers) or '?'}) + Kokkos ({', '.join(kk_vers) or '?'}) + Symmetrix MACE (cutoff {', '.join(f'{c} A' for c in cutoffs) or '6.5 A'})"))

    hw_table_html = "\n".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in hw_rows
    )
    hw_src_note = (
        f"Inferred from <code>{esc(Path(hw.hardware_info_path).name)}</code>"
        + (f" (captured {esc(hw.captured_at)})" if hw.captured_at else "")
        + (f" and <code>{esc(Path(hw.machine_env_path).name)}</code>." if hw.machine_env_path else ".")
        if hw.hardware_info_path
        else "No <code>hardware.info</code> file was found in the machine directory; topology is inferred from machine profile and benchmark logs."
    )

    # Master matrix rows
    matrix_rows_html = []
    for st in series_stats:
        gpus_str = ", ".join(str(g) for g in st["gpu_counts"])
        sat_str = f"{st['g1_sat_katom_s']:,.1f}" if st["g1_sat_katom_s"] else "—"
        g1_max_str = f"{st['g1_max_atoms']:,} (<code>{esc(st['g1_max_rep'])}</code>)" if st["g1_max_atoms"] else "—"
        peak_str = f"{st['peak_katom_s']:,.1f} ({st['peak_gpus']}G)" if st["peak_katom_s"] else "—"
        all_max_str = f"{st['all_max_atoms']:,} (<code>{esc(st['all_max_rep'])}</code>, {st['all_max_gpus']}G)" if st["all_max_atoms"] else "—"
        neigh_str = f"{st['ave_neighs']:.1f}" if st["ave_neighs"] else "—"
        matrix_rows_html.append(
            "<tr>"
            f"<td><strong>{esc(st['system_label'])}</strong></td>"
            f"<td>{esc(st['model_label'])}</td>"
            f"<td class='num'>{neigh_str}</td>"
            f"<td class='num'>{st['completed']} / {st['total']}</td>"
            f"<td>{esc(gpus_str)}</td>"
            f"<td class='num'>{sat_str}</td>"
            f"<td class='num'>{g1_max_str}</td>"
            f"<td class='num'>{peak_str}</td>"
            f"<td class='num'>{all_max_str}</td>"
            "</tr>"
        )

    # Speedup comparison summary table
    speedup_section_html = ""
    if ratios_by_sys:
        sp_rows = []
        for sk, sl in systems:
            pair_keys = sorted({
                (row["baseline_model"], row["model_label"])
                for row in comp_rows
                if row["system_key"] == sk and row["speedup_vs_model"] is not None
            })
            for base_m, cmp_m in pair_keys:
                small_r = [
                    row["speedup_vs_model"] for row in comp_rows
                    if row["system_key"] == sk and row["baseline_model"] == base_m and row["model_label"] == cmp_m
                    and row["speedup_vs_model"] is not None and row["atoms"] < 4000
                ]
                large_r = sorted(
                    row["speedup_vs_model"] for row in comp_rows
                    if row["system_key"] == sk and row["baseline_model"] == base_m and row["model_label"] == cmp_m
                    and row["speedup_vs_model"] is not None and row["atoms"] >= 4000
                )
                matched_n = len(small_r) + len(large_r)
                if matched_n == 0:
                    continue
                small_s = f"{min(small_r):.2f}x – {max(small_r):.2f}x" if small_r else "—"
                large_s = f"{min(large_r):.2f}x – {max(large_r):.2f}x" if large_r else "—"
                med_s = f"{large_r[len(large_r)//2]:.2f}x" if large_r else "—"
                sp_rows.append(
                    f"<tr><td><strong>{esc(sl)}</strong></td><td><code>{esc(base_m)}</code> vs. <code>{esc(cmp_m)}</code></td>"
                    f"<td class='num'>{matched_n}</td><td class='num'>{small_s}</td>"
                    f"<td class='num'>{large_s}</td><td class='num'>{med_s}</td></tr>"
                )
        if sp_rows:
            speedup_section_html = f"""
      <h3>Cross-Model Speedup Summary (<code>{esc(comp_desc)}</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>System</th><th>Comparison</th><th class="num">Matched Pairs</th><th class="num">Speedup (1k–2k atoms)</th><th class="num">Speedup (&gt;=4k atoms)</th><th class="num">Median (&gt;=4k atoms)</th></tr></thead>
          <tbody>{''.join(sp_rows)}</tbody>
        </table>
      </div>"""

    # Key findings bullets
    neigh_parts = []
    for sk, sl in systems:
        vals = [st["ave_neighs"] for st in series_stats if st["system_key"] == sk and st["ave_neighs"]]
        if vals:
            neigh_parts.append(f"{esc(sl)} (~{sum(vals)/len(vals):.0f} neighs/atom)")
    multi_node = [r for r in completed if r.gpus > gpus_per_node]
    findings_items = [
        f"<li><strong>Scope discovered:</strong> <strong>{len(run_dirs)}</strong> benchmark run suites across <strong>{len(systems)}</strong> systems ({esc(', '.join(sl for _, sl in systems))}) and <strong>{len(models)}</strong> model variants ({esc(', '.join(models))}).</li>",
        f"<li><strong>Configurations parsed:</strong> {len(records)} deduplicated runs ({len(completed)} completed"
        + (f", {len(other_runs)} partial/incomplete" if other_runs else "")
        + f"); {gpus_per_node} GPUs/node ({', '.join(esc(al._format_gpu_short(g, gpus_per_node)) for g in all_gpus)}), {', '.join(str(t) for t in omp_threads) or '?'} OpenMP threads/GPU.</li>",
    ]
    mods_html = _format_modules_summary(hw, as_html=True)
    if mods_html:
        findings_items.append(f"<li><strong>Modules used:</strong> {mods_html}.</li>")
    if best and best.katom_step_per_s is not None:
        findings_items.append(
            f"<li><strong>Peak aggregate throughput:</strong> <strong>{best.katom_step_per_s:,.1f} katom-step/s</strong> ({best.msteps_per_day:.3f} million steps/day) on <strong>{esc(best.system_label)}</strong> with <strong>{esc(best.model_label)}</strong> (<code>{esc(best.rep_label)}</code>, {best.atoms:,} atoms, {esc(al._format_gpu_label(best.gpus, gpus_per_node))}).</li>"
        )
    if ratios_by_sys:
        per_sys_str = "; ".join(f"{esc(sl)}: {min(vals):.2f}x–{max(vals):.2f}x" for sl, vals in ratios_by_sys.items())
        findings_items.append(
            f"<li><strong>Model speedup (<code>{esc(comp_desc)}</code>, &gt;=4k atoms):</strong> <strong>{min(all_ratios):.2f}x–{max(all_ratios):.2f}x</strong> faster ({per_sys_str}).</li>"
        )
    if neigh_parts:
        findings_items.append(
            f"<li><strong>Neighbor-density impact (6.5 A cutoff):</strong> {', '.join(neigh_parts)}.</li>"
        )
    if multi_node:
        mn_best = max(multi_node, key=lambda r: r.katom_step_per_s or 0.0)
        findings_items.append(
            f"<li><strong>Multi-node scaling:</strong> observed up to <strong>{esc(al._format_gpu_label(mn_best.gpus, gpus_per_node))}</strong> on {esc(mn_best.system_label)} ({esc(mn_best.model_label)}), reaching {mn_best.katom_step_per_s:,.1f} katom-step/s at {mn_best.atoms:,} atoms.</li>"
        )

    def _render_script_box(item: dict, open_by_default: bool = False) -> str:
        open_attr = " open" if open_by_default else ""
        return (
            f'      <details class="script-box"{open_attr}>\n'
            f'        <summary>\n'
            f'          <span class="script-head"><code>{esc(item["title"])}</code>'
            f'<span class="script-path">{esc(item["rel_path"])}</span></span>\n'
            f'          <button type="button" class="copy-btn">Copy</button>\n'
            f'        </summary>\n'
            f'        <pre class="script-code"><code>{esc(item["content"])}</code></pre>\n'
            f'      </details>'
        )

    scripts_section_html = ""
    if scripts_bundle and any(scripts_bundle.values()):
        parts: list[str] = ['    <section id="scripts" class="panel">', "      <h2>Build &amp; Run Scripts</h2>"]
        if scripts_bundle.get("build"):
            parts.append("      <h3>Build Scripts</h3>")
            for idx_b, item in enumerate(scripts_bundle["build"]):
                parts.append(_render_script_box(item, open_by_default=(idx_b == 0)))
        if scripts_bundle.get("launcher"):
            parts.append("      <h3>Machine Profile &amp; Shared Launcher</h3>")
            for item in scripts_bundle["launcher"]:
                parts.append(_render_script_box(item, open_by_default=False))
        if scripts_bundle.get("runs"):
            parts.append("      <h3>Run Scripts &amp; LAMMPS Inputs</h3>")
            seen_suites: list[str] = []
            by_suite: dict[str, list[dict]] = defaultdict(list)
            for item in scripts_bundle["runs"]:
                st = item.get("suite", "runs")
                if st not in by_suite:
                    seen_suites.append(st)
                by_suite[st].append(item)
            for idx_s, st in enumerate(seen_suites):
                inner = "\n".join(_render_script_box(it, open_by_default=False) for it in by_suite[st])
                open_attr = " open" if idx_s == 0 else ""
                parts.append(
                    f'      <details class="suite-box"{open_attr}>\n'
                    f'        <summary><span class="script-head"><code>{esc(st)}</code>'
                    f'<span class="script-path">{len(by_suite[st])} files</span></span></summary>\n'
                    f'        <div class="suite-body">\n{inner}\n        </div>\n'
                    f'      </details>'
                )
        parts.append("    </section>")
        scripts_section_html = "\n".join(parts)

    back_link_html = (
        f'    <a href="{esc(back_href)}">&larr; All Reports</a>\n'
        if back_href
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-bs-theme="light" data-report-theme="blue">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{esc(hw.machine_title)} — LAMMPS + Symmetrix MACE Benchmark Report</title>
  {bootstrap_css_tag}
  {vega_script_tags}
  <style>
    :root,
    [data-report-theme="blue"] {{
      --bs-primary: #0d6efd;
      --bs-primary-rgb: 13, 110, 253;
      --bg: #f4f7fb;
      --card: #ffffff;
      --surface-subtle: #f8fafc;
      --nav-bg: rgba(255, 255, 255, 0.94);
      --text: #1b2430;
      --heading: #0f172a;
      --muted: #5b6778;
      --border: #dfe5ee;
      --border-strong: #cbd5e1;
      --accent: #0d6efd;
      --accent-hover: #0b5ed7;
      --accent-soft: #e7f1ff;
      --hero-bg: linear-gradient(135deg, #0f172a 0%, #0d6efd 135%);
      --hero-sub: #dbeafe;
      --code-bg: #eef2f6;
      --hover-row: #f1f5f9;
      --chart-grid: #e2e8f0;
      --chart-axis: #cbd5e1;
      --chart-text: #334155;
      --chart-ideal: #111827;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
      --bs-body-bg: var(--bg);
      --bs-body-color: var(--text);
      --bs-border-color: var(--border);
      --bs-heading-color: var(--heading);
      --bs-link-color: var(--accent);
      --bs-code-color: var(--accent);
    }}
    [data-report-theme="indigo"] {{
      --bs-primary: #6610f2;
      --bs-primary-rgb: 102, 16, 242;
      --bg: #f6f5fc;
      --card: #ffffff;
      --surface-subtle: #faf9ff;
      --nav-bg: rgba(255, 255, 255, 0.94);
      --text: #1e1b2e;
      --heading: #161130;
      --muted: #5f5b78;
      --border: #e2ddf2;
      --border-strong: #cdc5e8;
      --accent: #6610f2;
      --accent-hover: #520dc2;
      --accent-soft: #f0e7ff;
      --hero-bg: linear-gradient(135deg, #1a103d 0%, #6610f2 135%);
      --hero-sub: #e9d8fd;
      --code-bg: #efecf8;
      --hover-row: #f5f3ff;
    }}
    [data-report-theme="teal"] {{
      --bs-primary: #0d9488;
      --bs-primary-rgb: 13, 148, 136;
      --bg: #f3f9f8;
      --card: #ffffff;
      --surface-subtle: #f7fbfa;
      --nav-bg: rgba(255, 255, 255, 0.94);
      --text: #162624;
      --heading: #0c1f1d;
      --muted: #526a67;
      --border: #d5e7e4;
      --border-strong: #b8d6d1;
      --accent: #0d9488;
      --accent-hover: #0f766e;
      --accent-soft: #e6f7f5;
      --hero-bg: linear-gradient(135deg, #0b2926 0%, #0d9488 135%);
      --hero-sub: #ccfbf1;
      --code-bg: #e8f2f0;
      --hover-row: #f0fdfa;
    }}
    [data-report-theme="amber"] {{
      --bs-primary: #d97706;
      --bs-primary-rgb: 217, 119, 6;
      --bg: #faf7f2;
      --card: #ffffff;
      --surface-subtle: #fcfaf6;
      --nav-bg: rgba(255, 255, 255, 0.94);
      --text: #272018;
      --heading: #1c150e;
      --muted: #6e6254;
      --border: #eadfce;
      --border-strong: #d9c8ae;
      --accent: #d97706;
      --accent-hover: #b45309;
      --accent-soft: #fef3c7;
      --hero-bg: linear-gradient(135deg, #291d12 0%, #b45309 135%);
      --hero-sub: #fde68a;
      --code-bg: #f4ede2;
      --hover-row: #fffbeb;
    }}
    [data-report-theme="dark"] {{
      --bs-primary: #6ea8fe;
      --bs-primary-rgb: 110, 168, 254;
      --bg: #0f172a;
      --card: #1e293b;
      --surface-subtle: #162032;
      --nav-bg: rgba(15, 23, 42, 0.92);
      --text: #e2e8f0;
      --heading: #f8fafc;
      --muted: #94a3b8;
      --border: #334155;
      --border-strong: #475569;
      --accent: #6ea8fe;
      --accent-hover: #3d8bfd;
      --accent-soft: rgba(110, 168, 254, 0.16);
      --hero-bg: linear-gradient(135deg, #020617 0%, #1e3a8a 125%);
      --hero-sub: #cbd5e1;
      --code-bg: #0f172a;
      --hover-row: #26354d;
      --chart-grid: #334155;
      --chart-axis: #475569;
      --chart-text: #cbd5e1;
      --chart-ideal: #f8fafc;
      --shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      --bs-body-bg: var(--bg);
      --bs-body-color: var(--text);
      --bs-border-color: var(--border);
      --bs-heading-color: var(--heading);
      --bs-link-color: var(--accent);
      --bs-code-color: var(--accent);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header.hero {{
      background: var(--hero-bg);
      color: #ffffff;
      padding: 1.6rem 2rem 1.35rem;
      border-bottom: 3px solid var(--accent);
    }}
    header.hero h1 {{
      margin: 0 0 0.25rem;
      font-size: 1.65rem;
      font-weight: 700;
      color: #ffffff;
    }}
    header.hero p {{
      margin: 0;
      color: var(--hero-sub);
      font-size: 0.95rem;
    }}
    nav.topnav {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--nav-bg);
      backdrop-filter: blur(6px);
      border-bottom: 1px solid var(--border);
      padding: 0.55rem 2rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem 1.1rem;
    }}
    nav.topnav a {{
      color: var(--muted);
      text-decoration: none;
      font-size: 0.87rem;
      font-weight: 600;
      padding: 0.2rem 0.45rem;
      border-radius: 5px;
    }}
    nav.topnav a:hover {{
      color: var(--accent);
      background: var(--accent-soft);
    }}
    .theme-switcher {{
      margin-left: auto;
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.82rem;
      color: var(--muted);
      font-weight: 600;
    }}
    .theme-switcher select {{
      padding: 0.22rem 0.5rem;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      background: var(--card);
      color: var(--text);
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    main {{
      max-width: 1420px;
      margin: 0 auto;
      padding: 1.35rem 1.5rem 3rem;
    }}
    section.panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem 1.4rem;
      margin-bottom: 1.25rem;
      box-shadow: var(--shadow);
    }}
    h2 {{
      margin: 0 0 0.85rem;
      font-size: 1.22rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.4rem;
      color: var(--heading);
    }}
    h3 {{
      margin: 1.1rem 0 0.6rem;
      font-size: 1.02rem;
      color: var(--heading);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1rem;
    }}
    .kpi-card {{
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 0.8rem 1rem;
    }}
    .kpi-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      font-weight: 700;
    }}
    .kpi-value {{
      font-size: 1.25rem;
      font-weight: 700;
      margin: 0.2rem 0;
      color: var(--heading);
    }}
    .kpi-sub {{
      font-size: 0.81rem;
      color: var(--muted);
    }}
    ul.findings {{
      margin: 0.4rem 0 0;
      padding-left: 1.25rem;
    }}
    ul.findings li {{ margin-bottom: 0.35rem; }}
    code {{
      background: var(--code-bg);
      padding: 0.1rem 0.35rem;
      border-radius: 4px;
      font-size: 0.86em;
    }}
    .note-box {{
      background: #fffbeb;
      border: 1px solid #fde68a;
      border-left: 4px solid #d97706;
      border-radius: 6px;
      padding: 0.65rem 0.9rem;
      font-size: 0.88rem;
      color: #78350f;
      margin-top: 0.8rem;
    }}
    .offline-banner {{
      display: none;
      background: var(--accent-soft);
      border: 1px solid var(--border-strong);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 0.55rem 0.9rem;
      margin-bottom: 1rem;
      font-size: 0.86rem;
      color: var(--text);
    }}
    .svg-chart-wrap {{
      position: relative;
      width: 100%;
    }}
    .svg-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem 0.6rem;
      margin-bottom: 0.4rem;
      font-size: 0.8rem;
    }}
    .svg-leg-item {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.14rem 0.5rem;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--card);
      color: var(--text);
      cursor: pointer;
      user-select: none;
    }}
    .svg-leg-item.off {{
      opacity: 0.38;
      text-decoration: line-through;
    }}
    .svg-leg-swatch {{
      width: 11px;
      height: 11px;
      border-radius: 50%;
      display: inline-block;
    }}
    .svg-tooltip {{
      position: fixed;
      z-index: 9999;
      pointer-events: none;
      display: none;
      background: rgba(15, 23, 42, 0.94);
      color: #f8fafc;
      padding: 0.5rem 0.7rem;
      border-radius: 6px;
      font-size: 0.79rem;
      line-height: 1.42;
      box-shadow: 0 6px 18px rgba(15, 23, 42, 0.28);
      max-width: 300px;
    }}
    .svg-tooltip strong {{ color: #93c5fd; }}
    .vega-embed {{ width: 100%; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.75rem 1.2rem;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.7rem 0.95rem;
      margin-bottom: 0.85rem;
      font-size: 0.86rem;
    }}
    .ctrl-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem;
    }}
    .ctrl-group > label.title {{
      font-weight: 700;
      color: var(--heading);
      margin-right: 0.15rem;
    }}
    .controls select, .controls input[type="text"] {{
      padding: 0.28rem 0.5rem;
      border: 1px solid var(--border-strong);
      border-radius: 5px;
      background: var(--card);
      font-size: 0.85rem;
      color: var(--text);
    }}
    .pill-check {{
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      padding: 0.18rem 0.5rem;
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      background: var(--card);
      color: var(--text);
      cursor: pointer;
      user-select: none;
    }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-bottom: 0.8rem;
    }}
    .tab-btn {{
      padding: 0.38rem 0.85rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--surface-subtle);
      color: var(--text);
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }}
    .chart-box {{
      width: 100%;
      min-height: 390px;
    }}
    .chart-grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1rem;
    }}
    .fallback-img {{
      max-width: 100%;
      height: auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      display: block;
      margin: 0.5rem auto;
    }}
    .table-wrap {{
      overflow-x: auto;
      margin-top: 0.5rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    th, td {{
      padding: 0.44rem 0.6rem;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      background: var(--surface-subtle);
      font-weight: 700;
      color: var(--heading);
    }}
    th.sortable {{
      cursor: pointer;
      user-select: none;
    }}
    th.sortable:hover {{ background: var(--hover-row); }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr:hover td {{ background: var(--hover-row); }}
    .status-badge {{
      display: inline-block;
      padding: 0.1rem 0.45rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }}
    .st-completed {{ background: #dcfce7; color: #166534; }}
    .st-oom {{ background: #fee2e2; color: #991b1b; }}
    .st-other {{ background: #fef3c7; color: #92400e; }}
    .muted {{ color: var(--muted); font-size: 0.86rem; }}
    details.script-box, details.suite-box {{
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-subtle);
      margin-bottom: 0.65rem;
    }}
    details.script-box > summary, details.suite-box > summary {{
      cursor: pointer;
      padding: 0.55rem 0.85rem;
      font-weight: 600;
      font-size: 0.9rem;
      color: var(--heading);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      list-style: none;
    }}
    details.script-box > summary::-webkit-details-marker,
    details.suite-box > summary::-webkit-details-marker {{ display: none; }}
    details.suite-box > .suite-body {{
      padding: 0.35rem 0.75rem 0.75rem;
      background: var(--card);
      border-top: 1px solid var(--border);
      border-radius: 0 0 8px 8px;
    }}
    .script-head {{
      display: flex;
      align-items: center;
      gap: 0.55rem;
      flex-wrap: wrap;
    }}
    .script-path {{
      color: var(--muted);
      font-size: 0.8rem;
      font-weight: 500;
    }}
    .copy-btn {{
      padding: 0.2rem 0.55rem;
      border: 1px solid var(--border-strong);
      border-radius: 5px;
      background: var(--card);
      color: var(--text);
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .copy-btn:hover {{
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
    }}
    pre.script-code {{
      margin: 0;
      padding: 0.85rem 1rem;
      background: #0f172a;
      color: #e2e8f0;
      border-top: 1px solid var(--border);
      border-radius: 0 0 8px 8px;
      overflow-x: auto;
      font-size: 0.8rem;
      line-height: 1.45;
      white-space: pre;
    }}
  </style>
</head>
<body>
  <header class="hero">
    <h1>{esc(hw.machine_title)} — LAMMPS + Symmetrix MACE Interactive Benchmark Report</h1>
    <p>Auto-discovered across {len(run_dirs)} run suites, {len(systems)} material systems, and {len(models)} model variants ({len(records)} unique configurations)</p>
  </header>

  <nav class="topnav">
{back_link_html}    <a href="#overview">Summary</a>
    <a href="#hardware">Hardware</a>
    <a href="#explorer">Interactive Explorer</a>
    <a href="#comparison">Model Comparison</a>
    <a href="#scaling">Strong &amp; Weak Scaling</a>
    <a href="#systems">Per-System Details</a>
    <a href="#runs">Full Run Table</a>
    <a href="#scripts">Build &amp; Run Scripts</a>
    <div class="theme-switcher">
      <label for="theme-select">Theme:</label>
      <select id="theme-select" class="form-select form-select-sm" aria-label="Color theme">
        <option value="blue">Bootstrap Blue</option>
        <option value="indigo">Indigo</option>
        <option value="teal">Teal</option>
        <option value="amber">Amber</option>
        <option value="dark">Dark Slate</option>
      </select>
    </div>
  </nav>

  <main>
    <div id="offline-banner" class="offline-banner">
      Vega-Lite CDN unavailable — rendering interactive charts with the built-in offline SVG engine (hover over points/bars for full metrics, click legend pills to toggle series).
    </div>
    <div id="svg-tooltip" class="svg-tooltip"></div>

    <section id="overview" class="panel">
      <h2>Summary</h2>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Run Suites &amp; Logs</div>
          <div class="kpi-value">{len(completed)} / {len(records)} completed</div>
          <div class="kpi-sub">{len(run_dirs)} suites, {len(other_runs)} partial</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Node GPU Spec</div>
          <div class="kpi-value">{esc(gpu_spec_val)}</div>
          <div class="kpi-sub">{esc(gpu_spec_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Peak Aggregate Throughput</div>
          <div class="kpi-value">{esc(peak_val)}</div>
          <div class="kpi-sub">{esc(peak_sub)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Cross-Model Speedup</div>
          <div class="kpi-value">{esc(speedup_val)}</div>
          <div class="kpi-sub">{esc(speedup_sub)}</div>
        </div>
      </div>
      <ul class="findings">
        {''.join(findings_items)}
      </ul>
    </section>

    <section id="hardware" class="panel">
      <h2>Node Hardware &amp; Software Profile</h2>
      <p class="muted">{hw_src_note}</p>
      <div class="table-wrap">
        <table>
          <tbody>{hw_table_html}</tbody>
        </table>
      </div>
    </section>

    <section id="explorer" class="panel">
      <h2>Interactive Multi-Model &amp; Cross-System Explorer</h2>
      <div class="controls">
        <div class="ctrl-group">
          <label class="title" for="exp-y">Y Metric:</label>
          <select id="exp-y">
            <option value="msteps_per_day" selected>Simulation Speed (million steps/day)</option>
            <option value="ms_per_step">Time per Step (ms/step)</option>
            <option value="katom_step_per_s">Aggregate Throughput (katom-step/s)</option>
            <option value="katom_step_per_s_per_gpu">Per-GPU Throughput (katom-step/s/GPU)</option>
            <option value="loop_time_s">Loop Time (s)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="exp-x">X Axis:</label>
          <select id="exp-x">
            <option value="atoms">Total Atoms</option>
            <option value="atoms_per_gpu">Atoms / GPU</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="exp-scale">Scale:</label>
          <select id="exp-scale">
            <option value="log-log" selected>Log-Log</option>
            <option value="log-linear">Log X / Linear Y</option>
            <option value="linear-linear">Linear-Linear</option>
          </select>
        </div>
      </div>
      <div class="controls">
        <div class="ctrl-group" id="exp-systems"><label class="title" id="exp-systems-title">Systems (color):</label></div>
        <div class="ctrl-group" id="exp-models"><label class="title" id="exp-models-title">Models (line):</label></div>
        <div class="ctrl-group" id="exp-gpus"><label class="title" id="exp-gpus-title">GPUs (shape):</label></div>
      </div>
      <div id="chart-explorer" class="chart-box"></div>
    </section>

    <section id="comparison" class="panel">
      <h2>Cross-System Model Comparison</h2>
      <div class="tabs" id="bar-tabs">
        <button class="tab-btn active" data-metric="g1_sat_katom_s">1-GPU Saturated Throughput</button>
        <button class="tab-btn" data-metric="peak_katom_s">Peak Aggregate Throughput</button>
        <button class="tab-btn" data-metric="g1_max_atoms">1-GPU Max Completed Atoms</button>
      </div>
      <div id="chart-bars" class="chart-box" style="min-height: 400px;"></div>

      <h3>Master Benchmark Matrix</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>System</th><th>Model</th><th class="num">Neighs/Atom</th>
              <th class="num">Completed</th><th>GPUs Tested</th>
              <th class="num">1G Sat. (katom-step/s)</th><th class="num">1G Max Atoms</th>
              <th class="num">Peak Throughput</th><th class="num">Overall Max Atoms</th>
            </tr>
          </thead>
          <tbody>{''.join(matrix_rows_html)}</tbody>
        </table>
      </div>
      {speedup_section_html}
    </section>

    <section id="scaling" class="panel">
      <h2>Strong &amp; Weak Scaling (All Models Overlaid)</h2>
      <div class="controls">
        <div class="ctrl-group" id="scaling-models"><label class="title">Models:</label></div>
      </div>
      <div class="chart-grid-2">
        <div>
          <h3>Strong Scaling</h3>
          <div class="controls">
            <div class="ctrl-group">
              <label class="title" for="strong-sys">System:</label>
              <select id="strong-sys"></select>
            </div>
            <div class="ctrl-group">
              <label class="title" for="strong-metric">Metric:</label>
              <select id="strong-metric">
                <option value="efficiency_pct">Parallel Efficiency (%)</option>
                <option value="speedup">Speedup (x)</option>
              </select>
            </div>
            <div class="ctrl-group">
              <label class="title" for="strong-base">Baselines:</label>
              <select id="strong-base">
                <option value="1">1-GPU baseline only</option>
                <option value="all">All baselines</option>
              </select>
            </div>
          </div>
          <div id="strong-atom-legend" class="controls" style="padding:0.45rem 0.75rem;font-size:0.8rem;gap:0.4rem 0.85rem;"></div>
          <div id="chart-strong" class="chart-box"></div>
        </div>
        <div>
          <h3>Weak Scaling (Constant Atoms / GPU)</h3>
          <div class="controls">
            <div class="ctrl-group">
              <label class="title" for="weak-sys">System:</label>
              <select id="weak-sys"></select>
            </div>
            <div class="ctrl-group">
              <label class="title" for="weak-metric">Metric:</label>
              <select id="weak-metric">
                <option value="weak_eff_pct">Weak-Scaling Efficiency (%)</option>
                <option value="msteps_per_day">Simulation Speed (million steps/day)</option>
                <option value="ms_per_step">Time per Step (ms/step)</option>
              </select>
            </div>
            <div class="ctrl-group">
              <label class="title" for="weak-base">Baselines:</label>
              <select id="weak-base">
                <option value="1">1-GPU baseline only</option>
                <option value="all">All baselines</option>
              </select>
            </div>
          </div>
          <div id="weak-atom-legend" class="controls" style="padding:0.45rem 0.75rem;font-size:0.8rem;gap:0.4rem 0.85rem;"></div>
          <div id="chart-weak" class="chart-box"></div>
        </div>
      </div>
    </section>

    <section id="systems" class="panel">
      <h2>Per-System Detailed View</h2>
      <div class="tabs" id="sys-tabs"></div>
      <div id="sys-models-charts"></div>
    </section>

    <section id="runs" class="panel">
      <h2>Full Deduplicated Run Table <span id="runs-count" class="muted"></span></h2>
      <div class="controls">
        <div class="ctrl-group">
          <label class="title" for="tbl-sys">System:</label>
          <select id="tbl-sys"><option value="ALL">All</option></select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="tbl-model">Model:</label>
          <select id="tbl-model"><option value="ALL">All</option></select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="tbl-gpu">GPUs:</label>
          <select id="tbl-gpu"><option value="ALL">All</option></select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="tbl-status">Status:</label>
          <select id="tbl-status"><option value="ALL">All</option></select>
        </div>
        <div class="ctrl-group">
          <label class="title" for="tbl-search">Search:</label>
          <input type="text" id="tbl-search" placeholder="grid, file, error..." />
        </div>
      </div>
      <div class="table-wrap" style="max-height: 520px; overflow-y: auto;">
        <table id="runs-table">
          <thead>
            <tr>
              <th class="sortable" data-col="system_label">System</th>
              <th class="sortable" data-col="model_label">Model</th>
              <th class="sortable" data-col="rep_label">Grid</th>
              <th class="sortable num" data-col="atoms">Atoms</th>
              <th class="sortable num" data-col="gpus">GPUs</th>
              <th class="sortable num" data-col="nodes">Nodes</th>
              <th class="sortable" data-col="status">Status</th>
              <th class="sortable num" data-col="loop_time_s">Loop (s)</th>
              <th class="sortable num" data-col="timesteps_per_s">Steps/s</th>
              <th class="sortable num" data-col="ms_per_step">ms/step</th>
              <th class="sortable num" data-col="msteps_per_day">Msteps/day</th>
              <th class="sortable num" data-col="katom_step_per_s">katom-step/s</th>
              <th class="sortable num" data-col="katom_step_per_s_per_gpu">katom-s/GPU</th>
              <th class="sortable num" data-col="mem_mb_per_rank">Mem (MB)</th>
              <th class="sortable" data-col="wall_time">Wall</th>
              <th class="sortable" data-col="filename">Log File</th>
            </tr>
          </thead>
          <tbody id="runs-tbody"></tbody>
        </table>
      </div>
    </section>

{scripts_section_html}
  </main>

  <script id="benchmark-data" type="application/json">{payload_json}</script>
  <script>
  (function() {{
    const DATA = JSON.parse(document.getElementById("benchmark-data").textContent);
    const HAS_VEGA = typeof window.vegaEmbed !== "undefined";
    const VL_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json";

    const SYS_MAP = Object.fromEntries(DATA.systems.map(s => [s.key, s]));
    const MODEL_MAP = Object.fromEntries(DATA.models.map(m => [m.label, m]));
    const GPU_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"];
    const DASH_SVG = {{ "-": "", "--": "6,4", "-.": "7,3,2,3", ":": "2,3" }};
    const DASH_VL = {{ "-": [1, 0], "--": [6, 4], "-.": [7, 3, 2, 3], ":": [2, 3] }};
    const SHAPE_VL = {{ "o": "circle", "s": "square", "^": "triangle-up", "D": "diamond", "v": "triangle-down", "P": "cross", "*": "star", "X": "cross" }};
    const SHAPE_PALETTE = ["circle", "square", "triangle-up", "diamond", "triangle-down", "cross", "triangle-right", "triangle-left"];
    const VIRIDIS_STOPS = [
      [68, 1, 84],
      [72, 40, 120],
      [62, 74, 137],
      [49, 104, 142],
      [38, 130, 142],
      [31, 158, 137],
      [53, 183, 121],
      [109, 205, 89],
      [180, 222, 44],
      [253, 231, 37],
    ];
    function viridisColor(t) {{
      const clamped = Math.max(0, Math.min(0.92, t));
      const scaled = clamped * (VIRIDIS_STOPS.length - 1);
      const i = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(scaled));
      const f = scaled - i;
      const c0 = VIRIDIS_STOPS[i], c1 = VIRIDIS_STOPS[i + 1];
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      return `#${{[r, g, b].map(v => v.toString(16).padStart(2, "0")).join("")}}`;
    }}
    function viridisMapForValues(vals) {{
      const uniq = [...new Set(vals.map(Number).filter(v => v > 0))].sort((a, b) => a - b);
      if (uniq.length <= 1) {{
        return Object.fromEntries(uniq.map(v => [v, viridisColor(0.45)]));
      }}
      const logs = uniq.map(v => Math.log10(v));
      const lo = logs[0], span = Math.max(1e-9, logs[logs.length - 1] - lo);
      return Object.fromEntries(uniq.map((v, i) => [v, viridisColor(((logs[i] - lo) / span) * 0.92)]));
    }}
    const GPU_SHAPE_MAP = Object.fromEntries(
      DATA.gpu_counts.map((g, i) => [g, SHAPE_PALETTE[i % SHAPE_PALETTE.length]])
    );

    function getCssVar(name, fallback) {{
      const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return val || fallback;
    }}

    const THEME_STORAGE_KEY = "mace-bench-theme";
    const themeSelectEl = document.getElementById("theme-select");
    function updateBackLinkTheme(chosen) {{
      const backLink = document.querySelector("nav.topnav a[href]");
      if (!backLink) return;
      const href = backLink.getAttribute("href") || "";
      if (!href || href.startsWith("#")) return;
      const base = href.split("?")[0];
      backLink.setAttribute("href", `${{base}}?theme=${{encodeURIComponent(chosen)}}`);
    }}
    function applyReportTheme(theme, rerender = false) {{
      const valid = new Set(["blue", "indigo", "teal", "amber", "dark"]);
      const chosen = valid.has(theme) ? theme : "blue";
      document.documentElement.setAttribute("data-report-theme", chosen);
      document.documentElement.setAttribute("data-bs-theme", chosen === "dark" ? "dark" : "light");
      if (themeSelectEl && themeSelectEl.value !== chosen) themeSelectEl.value = chosen;
      updateBackLinkTheme(chosen);
      try {{ localStorage.setItem(THEME_STORAGE_KEY, chosen); }} catch (_) {{}}
      if (rerender && typeof renderExplorer === "function") {{
        renderExplorer();
        renderBars();
        renderStrong();
        renderWeak();
        renderSystemTab();
      }}
    }}
    (() => {{
      let initial = "";
      try {{
        const params = new URLSearchParams(window.location.search);
        initial = params.get("theme") || "";
      }} catch (_) {{}}
      if (!initial) {{
        try {{ initial = localStorage.getItem(THEME_STORAGE_KEY) || ""; }} catch (_) {{}}
      }}
      if (initial) applyReportTheme(initial, false);
    }})();
    if (themeSelectEl) {{
      themeSelectEl.addEventListener("change", () => applyReportTheme(themeSelectEl.value, true));
    }}

    function svgDashSwatch(dashKey, color) {{
      const strokeCol = color || getCssVar("--chart-text", "#334155");
      const dash = DASH_SVG[dashKey] || "";
      const dashAttr = dash ? ` stroke-dasharray="${{dash}}"` : "";
      return `<svg width="22" height="10" viewBox="0 0 22 10" style="vertical-align:middle;flex-shrink:0;"><line x1="1" y1="5" x2="21" y2="5" stroke="${{strokeCol}}" stroke-width="2.2"${{dashAttr}} /></svg>`;
    }}

    function svgShapeSwatch(shape, color) {{
      const fillCol = color || getCssVar("--chart-text", "#334155");
      return `<svg width="14" height="14" viewBox="0 0 14 14" style="vertical-align:middle;flex-shrink:0;">${{svgMarker(shape || "circle", 7, 7, 4.4, fillCol)}}</svg>`;
    }}

    function assignShapesByColor(domain, colorOf) {{
      const colorCounts = new Map();
      return domain.map(item => {{
        const col = colorOf(item) || "#1f77b4";
        const idx = colorCounts.get(col) || 0;
        colorCounts.set(col, idx + 1);
        return SHAPE_PALETTE[idx % SHAPE_PALETTE.length];
      }});
    }}

    function svgMarker(shape, cx, cy, r, fill) {{
      const x = Number(cx), y = Number(cy);
      const xS = x.toFixed(1), yS = y.toFixed(1);
      const common = `fill="${{fill}}" stroke="#fff" stroke-width="0.9"`;
      switch (shape) {{
        case "square": {{
          const s = (r * 1.75).toFixed(1);
          const ox = (x - r * 0.875).toFixed(1), oy = (y - r * 0.875).toFixed(1);
          return `<rect x="${{ox}}" y="${{oy}}" width="${{s}}" height="${{s}}" ${{common}} />`;
        }}
        case "triangle-up": {{
          const pts = `${{xS}},${{(y - r * 1.15).toFixed(1)}} ${{(x + r * 1.05).toFixed(1)}},${{(y + r * 0.9).toFixed(1)}} ${{(x - r * 1.05).toFixed(1)}},${{(y + r * 0.9).toFixed(1)}}`;
          return `<polygon points="${{pts}}" ${{common}} />`;
        }}
        case "triangle-down": {{
          const pts = `${{xS}},${{(y + r * 1.15).toFixed(1)}} ${{(x + r * 1.05).toFixed(1)}},${{(y - r * 0.9).toFixed(1)}} ${{(x - r * 1.05).toFixed(1)}},${{(y - r * 0.9).toFixed(1)}}`;
          return `<polygon points="${{pts}}" ${{common}} />`;
        }}
        case "triangle-right": {{
          const pts = `${{(x + r * 1.15).toFixed(1)}},${{yS}} ${{(x - r * 0.9).toFixed(1)}},${{(y - r * 1.05).toFixed(1)}} ${{(x - r * 0.9).toFixed(1)}},${{(y + r * 1.05).toFixed(1)}}`;
          return `<polygon points="${{pts}}" ${{common}} />`;
        }}
        case "triangle-left": {{
          const pts = `${{(x - r * 1.15).toFixed(1)}},${{yS}} ${{(x + r * 0.9).toFixed(1)}},${{(y - r * 1.05).toFixed(1)}} ${{(x + r * 0.9).toFixed(1)}},${{(y + r * 1.05).toFixed(1)}}`;
          return `<polygon points="${{pts}}" ${{common}} />`;
        }}
        case "diamond": {{
          const d = r * 1.2;
          const pts = `${{xS}},${{(y - d).toFixed(1)}} ${{(x + d).toFixed(1)}},${{yS}} ${{xS}},${{(y + d).toFixed(1)}} ${{(x - d).toFixed(1)}},${{yS}}`;
          return `<polygon points="${{pts}}" ${{common}} />`;
        }}
        case "cross": {{
          const a = (r * 0.38).toFixed(1), b = (r * 1.1).toFixed(1);
          const x1 = (x - Number(b)).toFixed(1), x2 = (x - Number(a)).toFixed(1);
          const x3 = (x + Number(a)).toFixed(1), x4 = (x + Number(b)).toFixed(1);
          const y1 = (y - Number(b)).toFixed(1), y2 = (y - Number(a)).toFixed(1);
          const y3 = (y + Number(a)).toFixed(1), y4 = (y + Number(b)).toFixed(1);
          const d = `M${{x2}},${{y1}} H${{x3}} V${{y2}} H${{x4}} V${{y3}} H${{x3}} V${{y4}} H${{x2}} V${{y3}} H${{x1}} V${{y2}} H${{x2}} Z`;
          return `<path d="${{d}}" ${{common}} />`;
        }}
        default:
          return `<circle cx="${{xS}}" cy="${{yS}}" r="${{r.toFixed(1)}}" ${{common}} />`;
      }}
    }}

    const fmtNum = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toLocaleString(undefined, {{ minimumFractionDigits: d, maximumFractionDigits: d }});
    const fmtInt = (v) => (v === null || v === undefined) ? "—" : Number(v).toLocaleString();
    const escHtml = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[c]));
    const fmtTick = (v) => {{
      if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 === 0 ? 0 : 1) + "M";
      if (v >= 1e3) return (v / 1e3).toFixed(v % 1e3 === 0 ? 0 : 1) + "k";
      if (Math.abs(v) >= 10 || v === 0) return Number(v).toFixed(0);
      if (Math.abs(v) >= 1) return Number(v).toFixed(1).replace(/\\.0$/, "");
      return Number(v).toPrecision(2);
    }};

    const tooltipEl = document.getElementById("svg-tooltip");
    function showTip(evt, htmlStr) {{
      if (!tooltipEl) return;
      tooltipEl.innerHTML = htmlStr;
      tooltipEl.style.display = "block";
      const pad = 14;
      let left = evt.clientX + pad;
      let top = evt.clientY + pad;
      if (left + 290 > window.innerWidth) left = Math.max(8, evt.clientX - 280);
      if (top + 160 > window.innerHeight) top = Math.max(8, evt.clientY - 140);
      tooltipEl.style.left = left + "px";
      tooltipEl.style.top = top + "px";
    }}
    function hideTip() {{
      if (tooltipEl) tooltipEl.style.display = "none";
    }}

    function embedVega(containerId, spec) {{
      const el = document.getElementById(containerId);
      if (!el) return Promise.resolve();
      const textCol = getCssVar("--chart-text", "#334155");
      const gridCol = getCssVar("--chart-grid", "#e2e8f0");
      const axisCol = getCssVar("--chart-axis", "#cbd5e1");
      const themedSpec = {{
        ...spec,
        background: "transparent",
        config: {{
          ...(spec.config || {{}}),
          axis: {{
            domainColor: axisCol,
            gridColor: gridCol,
            tickColor: axisCol,
            labelColor: textCol,
            titleColor: textCol,
            ...((spec.config && spec.config.axis) || {{}}),
          }},
          legend: {{
            labelColor: textCol,
            titleColor: textCol,
            ...((spec.config && spec.config.legend) || {{}}),
          }},
          title: {{
            color: getCssVar("--heading", "#0f172a"),
            ...((spec.config && spec.config.title) || {{}}),
          }},
          view: {{
            stroke: axisCol,
            ...((spec.config && spec.config.view) || {{}}),
          }},
        }},
      }};
      return window.vegaEmbed(el, themedSpec, {{
        actions: {{ export: true, source: false, compiled: false, editor: false }},
        renderer: "svg",
      }});
    }}

    function renderSvgScatter(containerId, opts) {{
      const el = document.getElementById(containerId);
      if (!el) return;
      const {{ seriesList, xTitle, yTitle, xType = "linear", yType = "linear", title = "", idealLine = null }} = opts;
      const validSeries = seriesList
        .map(s => ({{
          ...s,
          points: s.points.filter(p => p.x != null && p.y != null && (xType !== "log" || p.x > 0) && (yType !== "log" || p.y > 0)),
        }}))
        .filter(s => s.points.length > 0);

      if (!validSeries.length) {{
        el.innerHTML = `<p class="muted">No matching data points to display.</p>`;
        return;
      }}

      const hidden = new Set();
      function draw() {{
        const active = validSeries.filter(s => !hidden.has(s.name));
        const allPts = active.flatMap(s => s.points);
        if (idealLine && idealLine.points) allPts.push(...idealLine.points);

        const W = Math.max(540, el.clientWidth || 720);
        const H = opts.height || 380;
        const pad = {{ t: title ? 36 : 16, r: 22, b: 48, l: 70 }};
        const pw = W - pad.l - pad.r;
        const ph = H - pad.t - pad.b;

        let xs = allPts.map(p => xType === "log" ? Math.log10(p.x) : p.x);
        let ys = allPts.map(p => yType === "log" ? Math.log10(p.y) : p.y);
        let xMin = xs.length ? Math.min(...xs) : 0;
        let xMax = xs.length ? Math.max(...xs) : 1;
        let yMin = ys.length ? Math.min(...ys) : 0;
        let yMax = ys.length ? Math.max(...ys) : 1;
        if (xMin === xMax) {{ xMin -= 0.5; xMax += 0.5; }}
        if (yMin === yMax) {{ yMin -= 0.5; yMax += 0.5; }}
        const xSpan = xMax - xMin;
        const ySpan = yMax - yMin;
        xMin -= xSpan * 0.04; xMax += xSpan * 0.04;
        if (yType === "linear" && yMin >= 0 && opts.zeroBase) yMin = 0;
        else yMin -= ySpan * 0.06;
        yMax += ySpan * 0.07;

        const mapX = v => pad.l + (((xType === "log" ? Math.log10(v) : v) - xMin) / (xMax - xMin)) * pw;
        const mapY = v => pad.t + ph - (((yType === "log" ? Math.log10(v) : v) - yMin) / (yMax - yMin)) * ph;

        function makeTicks(minV, maxV, isLog) {{
          if (isLog) {{
            const e0 = Math.floor(minV), e1 = Math.ceil(maxV);
            const t = [];
            for (let e = e0; e <= e1; e++) {{
              const val = Math.pow(10, e);
              if (e >= minV - 0.05 && e <= maxV + 0.05) t.push(val);
            }}
            return t;
          }}
          const n = 5, step = (maxV - minV) / n;
          return Array.from({{ length: n + 1 }}, (_, i) => minV + i * step);
        }}

        const xTicks = opts.xTickVals ? opts.xTickVals : makeTicks(xMin, xMax, xType === "log");
        const yTicks = makeTicks(yMin, yMax, yType === "log");

        const gridCol = getCssVar("--chart-grid", "#e2e8f0");
        const axisCol = getCssVar("--chart-axis", "#cbd5e1");
        const textCol = getCssVar("--chart-text", "#334155");
        const headingCol = getCssVar("--heading", "#0f172a");
        const idealCol = getCssVar("--chart-ideal", "#111827");

        let svgParts = [`<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:${{H}}px;display:block;font-family:inherit;">`];
        if (title) {{
          svgParts.push(`<text x="${{W / 2}}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="${{headingCol}}">${{escHtml(title)}}</text>`);
        }}
        // Grid + ticks
        xTicks.forEach(tv => {{
          const px = mapX(tv);
          if (px < pad.l - 1 || px > pad.l + pw + 1) return;
          svgParts.push(`<line x1="${{px.toFixed(1)}}" y1="${{pad.t}}" x2="${{px.toFixed(1)}}" y2="${{pad.t + ph}}" stroke="${{gridCol}}" stroke-dasharray="3,3" />`);
          svgParts.push(`<text x="${{px.toFixed(1)}}" y="${{pad.t + ph + 16}}" text-anchor="middle" font-size="11" fill="${{textCol}}">${{escHtml(fmtTick(tv))}}</text>`);
        }});
        yTicks.forEach(tv => {{
          const py = mapY(tv);
          if (py < pad.t - 1 || py > pad.t + ph + 1) return;
          svgParts.push(`<line x1="${{pad.l}}" y1="${{py.toFixed(1)}}" x2="${{pad.l + pw}}" y2="${{py.toFixed(1)}}" stroke="${{gridCol}}" stroke-dasharray="3,3" />`);
          svgParts.push(`<text x="${{pad.l - 8}}" y="${{(py + 4).toFixed(1)}}" text-anchor="end" font-size="11" fill="${{textCol}}">${{escHtml(fmtTick(tv))}}</text>`);
        }});
        svgParts.push(`<rect x="${{pad.l}}" y="${{pad.t}}" width="${{pw}}" height="${{ph}}" fill="none" stroke="${{axisCol}}" />`);
        svgParts.push(`<text x="${{pad.l + pw / 2}}" y="${{H - 8}}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${{headingCol}}">${{escHtml(xTitle)}}</text>`);
        svgParts.push(`<text x="16" y="${{pad.t + ph / 2}}" text-anchor="middle" transform="rotate(-90 16 ${{pad.t + ph / 2}})" font-size="11.5" font-weight="600" fill="${{headingCol}}">${{escHtml(yTitle)}}</text>`);

        if (idealLine && idealLine.points.length >= 2) {{
          const ptsAttr = idealLine.points.map(p => `${{mapX(p.x).toFixed(1)}},${{mapY(p.y).toFixed(1)}}`).join(" ");
          svgParts.push(`<polyline fill="none" stroke="${{idealCol}}" stroke-width="1.5" stroke-dasharray="4,4" points="${{ptsAttr}}" />`);
        }}

        const pointMeta = [];
        active.forEach(s => {{
          const ptsAttr = s.points.map(p => `${{mapX(p.x).toFixed(1)}},${{mapY(p.y).toFixed(1)}}`).join(" ");
          const dashAttr = s.dash ? ` stroke-dasharray="${{s.dash}}"` : "";
          svgParts.push(`<polyline fill="none" stroke="${{s.color}}" stroke-width="2" opacity="0.9"${{dashAttr}} points="${{ptsAttr}}" />`);
          s.points.forEach(p => {{
            const cx = mapX(p.x).toFixed(1), cy = mapY(p.y).toFixed(1);
            const idx = pointMeta.length;
            pointMeta.push({{ cx, cy, color: s.color, tip: p.tip }});
            svgParts.push(svgMarker(s.shape || "circle", cx, cy, 4.2, s.color));
            svgParts.push(`<circle class="svg-hit" data-idx="${{idx}}" cx="${{cx}}" cy="${{cy}}" r="10" fill="transparent" style="cursor:pointer;" />`);
          }});
        }});
        svgParts.push(`<circle id="${{containerId}}-ring" cx="-50" cy="-50" r="7" fill="none" stroke="#0f172a" stroke-width="2" style="pointer-events:none;display:none;" />`);
        svgParts.push(`</svg>`);

        const legHtml = validSeries.map(s => {{
          const dashAttr = s.dash ? ` stroke-dasharray="${{s.dash}}"` : "";
          return `<span class="svg-leg-item${{hidden.has(s.name) ? " off" : ""}}" data-series="${{escHtml(s.name)}}"><svg width="26" height="14" viewBox="0 0 26 14" style="flex-shrink:0;"><line x1="1" y1="7" x2="25" y2="7" stroke="${{s.color}}" stroke-width="2"${{dashAttr}} />${{svgMarker(s.shape || "circle", 13, 7, 4.0, s.color)}}</svg>${{escHtml(s.name)}}</span>`;
        }}).join("");
        el.innerHTML = `<div class="svg-chart-wrap"><div class="svg-legend">${{legHtml}}</div>${{svgParts.join("")}}</div>`;

        el.querySelectorAll(".svg-leg-item").forEach(item => {{
          item.addEventListener("click", () => {{
            const name = item.dataset.series;
            if (hidden.has(name)) hidden.delete(name);
            else hidden.add(name);
            draw();
          }});
        }});
        const ring = document.getElementById(`${{containerId}}-ring`);
        el.querySelectorAll(".svg-hit").forEach(hit => {{
          hit.addEventListener("mouseenter", evt => {{
            const meta = pointMeta[Number(hit.dataset.idx)];
            if (ring) {{
              ring.setAttribute("cx", meta.cx);
              ring.setAttribute("cy", meta.cy);
              ring.setAttribute("stroke", meta.color);
              ring.style.display = "block";
            }}
            showTip(evt, meta.tip);
          }});
          hit.addEventListener("mousemove", evt => {{
            const meta = pointMeta[Number(hit.dataset.idx)];
            showTip(evt, meta.tip);
          }});
          hit.addEventListener("mouseleave", () => {{
            if (ring) ring.style.display = "none";
            hideTip();
          }});
        }});
      }}
      draw();
    }}

    function renderSvgBars(containerId, opts) {{
      const el = document.getElementById(containerId);
      if (!el) return;
      const {{ categories, seriesList, yTitle }} = opts;
      const W = Math.max(540, el.clientWidth || 720);
      const H = opts.height || 380;
      const pad = {{ t: 24, r: 22, b: 50, l: 74 }};
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;
      const maxVal = Math.max(1, ...seriesList.flatMap(s => s.bars.map(b => b.value || 0))) * 1.12;
      const groupW = pw / Math.max(1, categories.length);
      const barW = Math.min(48, (groupW * 0.76) / Math.max(1, seriesList.length));

      const gridCol = getCssVar("--chart-grid", "#e2e8f0");
      const axisCol = getCssVar("--chart-axis", "#cbd5e1");
      const textCol = getCssVar("--chart-text", "#334155");
      const headingCol = getCssVar("--heading", "#0f172a");
      const yTicks = Array.from({{ length: 6 }}, (_, i) => (maxVal * i) / 5);
      let svgParts = [`<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:${{H}}px;display:block;font-family:inherit;">`];
      yTicks.forEach(tv => {{
        const py = pad.t + ph - (tv / maxVal) * ph;
        svgParts.push(`<line x1="${{pad.l}}" y1="${{py.toFixed(1)}}" x2="${{pad.l + pw}}" y2="${{py.toFixed(1)}}" stroke="${{gridCol}}" stroke-dasharray="3,3" />`);
        svgParts.push(`<text x="${{pad.l - 8}}" y="${{(py + 4).toFixed(1)}}" text-anchor="end" font-size="11" fill="${{textCol}}">${{escHtml(fmtTick(tv))}}</text>`);
      }});
      svgParts.push(`<rect x="${{pad.l}}" y="${{pad.t}}" width="${{pw}}" height="${{ph}}" fill="none" stroke="${{axisCol}}" />`);
      svgParts.push(`<text x="16" y="${{pad.t + ph / 2}}" text-anchor="middle" transform="rotate(-90 16 ${{pad.t + ph / 2}})" font-size="11.5" font-weight="600" fill="${{headingCol}}">${{escHtml(yTitle)}}</text>`);

      const barMeta = [];
      categories.forEach((cat, cIdx) => {{
        const gx = pad.l + (cIdx + 0.5) * groupW;
        svgParts.push(`<text x="${{gx.toFixed(1)}}" y="${{pad.t + ph + 18}}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${{headingCol}}">${{escHtml(cat)}}</text>`);
        seriesList.forEach((s, sIdx) => {{
          const b = s.bars[cIdx];
          if (!b || !b.value) return;
          const bh = (b.value / maxVal) * ph;
          const bx = gx + (sIdx - (seriesList.length - 1) / 2) * (barW + 4) - barW / 2;
          const by = pad.t + ph - bh;
          const idx = barMeta.length;
          barMeta.push({{ tip: b.tip }});
          svgParts.push(`<rect class="svg-bar" data-idx="${{idx}}" x="${{bx.toFixed(1)}}" y="${{by.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="3" fill="${{s.color}}" style="cursor:pointer;" />`);
          svgParts.push(`<text x="${{(bx + barW / 2).toFixed(1)}}" y="${{(by - 4).toFixed(1)}}" text-anchor="middle" font-size="10" fill="${{textCol}}">${{escHtml(fmtTick(b.value))}}</text>`);
        }});
      }});
      svgParts.push(`</svg>`);
      const legHtml = seriesList.map(s => `<span class="svg-leg-item"><span class="svg-leg-swatch" style="background:${{s.color}};"></span>${{escHtml(s.name)}}</span>`).join("");
      el.innerHTML = `<div class="svg-chart-wrap"><div class="svg-legend">${{legHtml}}</div>${{svgParts.join("")}}</div>`;
      el.querySelectorAll(".svg-bar").forEach(rect => {{
        rect.addEventListener("mouseenter", evt => showTip(evt, barMeta[Number(rect.dataset.idx)].tip));
        rect.addEventListener("mousemove", evt => showTip(evt, barMeta[Number(rect.dataset.idx)].tip));
        rect.addEventListener("mouseleave", hideTip);
      }});
    }}

    // Populate Explorer Controls
    const expSystemsDiv = document.getElementById("exp-systems");
    DATA.systems.forEach(s => {{
      const lbl = document.createElement("label");
      lbl.className = "pill-check";
      lbl.innerHTML = `<input type="checkbox" class="exp-system-cb" value="${{escHtml(s.key)}}" checked /> <span class="exp-sys-swatch" data-key="${{escHtml(s.key)}}"></span> ${{escHtml(s.label)}}`;
      expSystemsDiv.appendChild(lbl);
    }});

    const expModelsDiv = document.getElementById("exp-models");
    DATA.models.forEach(m => {{
      const lbl = document.createElement("label");
      lbl.className = "pill-check";
      lbl.innerHTML = `<input type="checkbox" class="exp-model-cb" value="${{escHtml(m.label)}}" checked /> <span class="exp-model-swatch" data-label="${{escHtml(m.label)}}"></span> ${{escHtml(m.label)}}`;
      expModelsDiv.appendChild(lbl);
    }});

    const gpn = DATA.machine.gpus_per_node || 4;
    const gpuDashKey = g => (g === 1 ? "-" : (g <= gpn ? "--" : ":"));
    const defaultGpus = new Set();
    if (DATA.gpu_counts.includes(1)) defaultGpus.add(1);
    const singleNodeMax = Math.max(...DATA.gpu_counts.filter(g => g <= gpn), 0);
    if (singleNodeMax) defaultGpus.add(singleNodeMax);
    const multiMax = Math.max(...DATA.gpu_counts.filter(g => g > gpn), 0);
    if (multiMax) defaultGpus.add(multiMax);
    if (defaultGpus.size === 0 && DATA.gpu_counts.length) defaultGpus.add(DATA.gpu_counts[0]);

    const expGpusDiv = document.getElementById("exp-gpus");
    DATA.gpu_counts.forEach(g => {{
      const lbl = document.createElement("label");
      lbl.className = "pill-check";
      const chk = defaultGpus.has(g) ? "checked" : "";
      lbl.innerHTML = `<input type="checkbox" class="exp-gpu-cb" value="${{g}}" ${{chk}} /> <span class="exp-gpu-swatch" data-gpus="${{g}}"></span> ${{g}}G`;
      expGpusDiv.appendChild(lbl);
    }});

    function updateExplorerControlSwatches(colorByModel) {{
      const sysTitle = document.getElementById("exp-systems-title");
      const modTitle = document.getElementById("exp-models-title");
      const gpuTitle = document.getElementById("exp-gpus-title");
      if (sysTitle) sysTitle.textContent = colorByModel ? "Systems:" : "Systems (color):";
      if (modTitle) modTitle.textContent = colorByModel ? "Models (color):" : "Models (line):";
      if (gpuTitle) gpuTitle.textContent = colorByModel ? "GPUs (line + shape):" : "GPUs (shape):";

      document.querySelectorAll(".exp-sys-swatch").forEach(el => {{
        const s = SYS_MAP[el.dataset.key];
        const col = colorByModel ? "#94a3b8" : (s?.color || "#1f77b4");
        el.innerHTML = `<span style="color:${{col}};font-weight:700;">●</span>`;
      }});
      document.querySelectorAll(".exp-model-swatch").forEach(el => {{
        const m = MODEL_MAP[el.dataset.label];
        if (colorByModel) {{
          el.innerHTML = `<span style="color:${{m?.color || "#1f77b4"}};font-weight:700;">●</span>`;
        }} else {{
          el.innerHTML = svgDashSwatch(m?.ls || "-");
        }}
      }});
      document.querySelectorAll(".exp-gpu-swatch").forEach(el => {{
        const g = Number(el.dataset.gpus);
        const sh = GPU_SHAPE_MAP[g];
        if (colorByModel) {{
          el.innerHTML = `${{svgDashSwatch(gpuDashKey(g))}}${{svgShapeSwatch(sh)}}`;
        }} else {{
          el.innerHTML = svgShapeSwatch(sh);
        }}
      }});
    }}

    const Y_TITLES = {{
      katom_step_per_s: "Aggregate Throughput (katom-step / s)",
      msteps_per_day: "Simulation Speed (million steps / day)",
      ms_per_step: "Time per Step (ms / step)",
      katom_step_per_s_per_gpu: "Per-GPU Throughput (katom-step / s / GPU)",
      loop_time_s: "Loop Time (s)",
    }};

    function buildExplorerSpec() {{
      const selSystems = new Set([...document.querySelectorAll(".exp-system-cb:checked")].map(el => el.value));
      const yKey = document.getElementById("exp-y").value;
      const xKey = document.getElementById("exp-x").value;
      const scale = document.getElementById("exp-scale").value;
      const [xType, yType] = scale.split("-");
      const selModels = new Set([...document.querySelectorAll(".exp-model-cb:checked")].map(el => el.value));
      const selGpus = new Set([...document.querySelectorAll(".exp-gpu-cb:checked")].map(el => Number(el.value)));
      const colorByModel = selSystems.size === 1 && selModels.size > 1;

      const rows = DATA.runs
        .filter(r => r.status === "completed" && selSystems.has(r.system_key) && selModels.has(r.model_label) && selGpus.has(r.gpus))
        .filter(r => r[xKey] != null && r[yKey] != null && (xType !== "log" || r[xKey] > 0) && (yType !== "log" || r[yKey] > 0))
        .map(r => ({{
          ...r,
          x_val: r[xKey],
          y_val: r[yKey],
          series: colorByModel ? `${{r.model_label}} (${{r.gpus}}G)` : `${{r.system_label}} | ${{r.model_label}} (${{r.gpus}}G)`,
          color_val: colorByModel ? (MODEL_MAP[r.model_label]?.color || "#1f77b4") : (SYS_MAP[r.system_key]?.color || "#1f77b4"),
          dash_key: colorByModel ? gpuDashKey(r.gpus) : (MODEL_MAP[r.model_label]?.ls || "-"),
        }}));

      const seriesDomain = [...new Set(rows.map(r => r.series))];
      const seriesColors = seriesDomain.map(s => rows.find(r => r.series === s).color_val);
      const seriesDashes = seriesDomain.map(s => DASH_VL[rows.find(r => r.series === s).dash_key] || [1, 0]);
      const seriesShapes = seriesDomain.map(s => GPU_SHAPE_MAP[rows.find(r => r.series === s).gpus] || "circle");
      const shapeBySeries = Object.fromEntries(seriesDomain.map((s, i) => [s, seriesShapes[i]]));
      const tooltipFields = [
        {{ field: "system_label", type: "nominal", title: "System" }},
        {{ field: "model_label", type: "nominal", title: "Model" }},
        {{ field: "rep_label", type: "nominal", title: "Grid" }},
        {{ field: "atoms", type: "quantitative", title: "Atoms", format: "," }},
        {{ field: "atoms_per_gpu", type: "quantitative", title: "Atoms/GPU", format: ",.0f" }},
        {{ field: "gpus", type: "quantitative", title: "GPUs" }},
        {{ field: "msteps_per_day", type: "quantitative", title: "Msteps/day", format: ".3f" }},
        {{ field: "timesteps_per_s", type: "quantitative", title: "Steps/s", format: ",.2f" }},
        {{ field: "ms_per_step", type: "quantitative", title: "ms/step", format: ",.3f" }},
        {{ field: "katom_step_per_s", type: "quantitative", title: "katom-step/s", format: ",.1f" }},
        {{ field: "katom_step_per_s_per_gpu", type: "quantitative", title: "katom-s/GPU", format: ",.1f" }},
        {{ field: "mem_mb_per_rank", type: "quantitative", title: "Mem/Rank (MB)", format: ",.1f" }},
      ];

      return {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 410,
        data: {{ values: rows }},
        layer: [
          {{
            mark: {{ type: "line", strokeWidth: 2 }},
            encoding: {{
              x: {{ field: "x_val", type: "quantitative", title: xKey === "atoms" ? "Number of Atoms" : "Atoms / GPU", scale: {{ type: xType }} }},
              y: {{ field: "y_val", type: "quantitative", title: Y_TITLES[yKey] || yKey, scale: {{ type: yType, zero: yType === "linear" }} }},
              color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: null }},
              strokeDash: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesDashes }}, legend: null }},
              order: {{ field: "x_val", type: "quantitative" }},
              opacity: {{ condition: {{ param: "series_sel", value: 0.92 }}, value: 0.14 }},
            }},
          }},
          {{
            mark: {{ type: "point", filled: true, size: 62 }},
            params: [
              {{ name: "grid", select: "interval", bind: "scales" }},
              {{ name: "series_sel", select: {{ type: "point", fields: ["series"] }}, bind: "legend" }},
            ],
            encoding: {{
              x: {{ field: "x_val", type: "quantitative", scale: {{ type: xType }} }},
              y: {{ field: "y_val", type: "quantitative", scale: {{ type: yType, zero: yType === "linear" }} }},
              color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: {{ orient: "bottom", columns: 3, title: null }} }},
              shape: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesShapes }}, legend: {{ orient: "bottom", columns: 3, title: null }} }},
              opacity: {{ condition: {{ param: "series_sel", value: 1.0 }}, value: 0.15 }},
              tooltip: tooltipFields,
            }},
          }},
        ],
        _shapeBySeries: shapeBySeries,
      }};
    }}

    function renderExplorer() {{
      const selSystemsCount = document.querySelectorAll(".exp-system-cb:checked").length;
      const selModelsCount = document.querySelectorAll(".exp-model-cb:checked").length;
      updateExplorerControlSwatches(selSystemsCount === 1 && selModelsCount > 1);
      const spec = buildExplorerSpec();
      if (HAS_VEGA) {{
        const {{ _shapeBySeries, ...cleanSpec }} = spec;
        embedVega("chart-explorer", cleanSpec);
        return;
      }}
      const yKey = document.getElementById("exp-y").value;
      const xKey = document.getElementById("exp-x").value;
      const [xType, yType] = document.getElementById("exp-scale").value.split("-");
      const grouped = new Map();
      spec.data.values.forEach(r => {{
        if (!grouped.has(r.series)) grouped.set(r.series, []);
        grouped.get(r.series).push(r);
      }});
      const seriesList = [...grouped.entries()].map(([name, arr]) => {{
        arr.sort((a, b) => a.x_val - b.x_val);
        return {{
          name,
          color: arr[0].color_val,
          dash: DASH_SVG[arr[0].dash_key] || "",
          shape: spec._shapeBySeries[name] || "circle",
          points: arr.map(r => ({{
            x: r.x_val,
            y: r.y_val,
            tip: `<strong>${{escHtml(r.system_label)}} | ${{escHtml(r.model_label)}}</strong><br>Grid: <code>${{escHtml(r.rep_label)}}</code> (${{fmtInt(r.atoms)}} atoms)<br>GPUs: ${{r.gpus}} (${{fmtNum(r.atoms_per_gpu, 0)}} atoms/GPU)<br>Speed: ${{fmtNum(r.msteps_per_day, 3)}} Msteps/day (${{fmtNum(r.timesteps_per_s, 1)}} steps/s, ${{fmtNum(r.ms_per_step, 3)}} ms/step)<br>Throughput: ${{fmtNum(r.katom_step_per_s, 1)}} katom-step/s (${{fmtNum(r.katom_step_per_s_per_gpu, 1)}}/GPU)<br>Mem/Rank: ${{fmtNum(r.mem_mb_per_rank, 1)}} MB`,
          }})),
        }};
      }});
      renderSvgScatter("chart-explorer", {{
        seriesList,
        xTitle: xKey === "atoms" ? "Number of Atoms" : "Atoms / GPU",
        yTitle: Y_TITLES[yKey] || yKey,
        xType,
        yType,
        zeroBase: yType === "linear",
      }});
    }}

    ["exp-y", "exp-x", "exp-scale"].forEach(id => {{
      document.getElementById(id).addEventListener("change", renderExplorer);
    }});
    document.querySelectorAll(".exp-system-cb, .exp-model-cb, .exp-gpu-cb").forEach(cb => cb.addEventListener("change", renderExplorer));

    // Bars section
    let activeBarMetric = "g1_sat_katom_s";
    const BAR_TITLES = {{
      g1_sat_katom_s: "1-GPU Saturated Throughput (katom-step / s)",
      peak_katom_s: "Peak Aggregate Throughput (katom-step / s)",
      g1_max_atoms: "1-GPU Maximum Completed Atoms",
    }};

    function buildBarsSpec() {{
      const statsMap = new Map(DATA.series_stats.map(s => [`${{s.system_key}}|||${{s.model_label}}`, s]));
      const rows = [];
      DATA.systems.forEach(s => {{
        DATA.models.forEach(m => {{
          const st = statsMap.get(`${{s.key}}|||${{m.label}}`);
          if (!st) return;
          rows.push({{
            system_label: s.label,
            model_label: m.label,
            value: st[activeBarMetric] || 0,
            ave_neighs: st.ave_neighs ? Number(st.ave_neighs.toFixed(1)) : null,
            peak_cfg: st.peak_gpus ? `${{st.peak_gpus}}G (${{st.peak_rep}})` : "—",
            g1_max_rep: st.g1_max_rep || "—",
          }});
        }});
      }});
      return {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 360,
        data: {{ values: rows }},
        mark: {{ type: "bar", cornerRadiusTopLeft: 3, cornerRadiusTopRight: 3 }},
        encoding: {{
          x: {{ field: "system_label", type: "nominal", sort: DATA.systems.map(s => s.label), title: null, axis: {{ labelAngle: -10 }} }},
          xOffset: {{ field: "model_label", type: "nominal", sort: DATA.models.map(m => m.label) }},
          y: {{ field: "value", type: "quantitative", title: BAR_TITLES[activeBarMetric] }},
          color: {{ field: "model_label", type: "nominal", scale: {{ domain: DATA.models.map(m => m.label), range: DATA.models.map(m => m.color) }}, legend: {{ orient: "top", title: null }} }},
          tooltip: [
            {{ field: "system_label", type: "nominal", title: "System" }},
            {{ field: "model_label", type: "nominal", title: "Model" }},
            {{ field: "value", type: "quantitative", title: BAR_TITLES[activeBarMetric], format: ",.1f" }},
            {{ field: "ave_neighs", type: "quantitative", title: "Ave neighs/atom", format: ".1f" }},
            {{ field: "peak_cfg", type: "nominal", title: "Peak config" }},
            {{ field: "g1_max_rep", type: "nominal", title: "1G max grid" }},
          ],
        }},
      }};
    }}

    function renderBars() {{
      const spec = buildBarsSpec();
      if (HAS_VEGA) {{
        embedVega("chart-bars", spec);
        return;
      }}
      const statsMap = new Map(DATA.series_stats.map(s => [`${{s.system_key}}|||${{s.model_label}}`, s]));
      const categories = DATA.systems.map(s => s.label);
      const seriesList = DATA.models.map(m => ({{
        name: m.label,
        color: m.color,
        bars: DATA.systems.map(s => {{
          const st = statsMap.get(`${{s.key}}|||${{m.label}}`);
          const val = st ? (st[activeBarMetric] || 0) : 0;
          return {{
            value: val,
            tip: `<strong>${{escHtml(s.label)}} | ${{escHtml(m.label)}}</strong><br>${{escHtml(BAR_TITLES[activeBarMetric])}}: ${{fmtNum(val, 1)}}<br>Ave neighs/atom: ${{st?.ave_neighs ? st.ave_neighs.toFixed(1) : "—"}}<br>Peak config: ${{st?.peak_gpus ? `${{st.peak_gpus}}G (${{escHtml(st.peak_rep)}})` : "—"}}`,
          }};
        }}),
      }}));
      renderSvgBars("chart-bars", {{ categories, seriesList, yTitle: BAR_TITLES[activeBarMetric], height: 370 }});
    }}

    document.querySelectorAll("#bar-tabs .tab-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll("#bar-tabs .tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeBarMetric = btn.dataset.metric;
        renderBars();
      }});
    }});

    // Strong & Weak Scaling selectors
    const scalingModelsDiv = document.getElementById("scaling-models");
    DATA.models.forEach(m => {{
      const lbl = document.createElement("label");
      lbl.className = "pill-check";
      const sh = SHAPE_VL[m.marker] || "circle";
      lbl.innerHTML = `<input type="checkbox" class="scaling-model-cb" value="${{escHtml(m.label)}}" checked /> ${{svgDashSwatch(m.ls || "-")}}${{svgShapeSwatch(sh)}} ${{escHtml(m.label)}}`;
      scalingModelsDiv.appendChild(lbl);
    }});

    const strongSysSel = document.getElementById("strong-sys");
    const weakSysSel = document.getElementById("weak-sys");
    DATA.systems.forEach(s => {{
      const o1 = document.createElement("option"); o1.value = s.key; o1.textContent = s.label; strongSysSel.appendChild(o1);
      const o2 = document.createElement("option"); o2.value = s.key; o2.textContent = s.label; weakSysSel.appendChild(o2);
    }});

    const strongHiddenAtoms = new Set();
    const weakHiddenApgs = new Set();

    function renderAtomColorLegend(containerId, title, colorMap, hiddenSet, onToggle) {{
      const el = document.getElementById(containerId);
      if (!el) return;
      const entries = Object.entries(colorMap || {{}})
        .map(([k, col]) => [Number(k), col])
        .sort((a, b) => a[0] - b[0]);
      if (!entries.length) {{
        el.innerHTML = `<span class="muted">No matching series</span>`;
        return;
      }}
      const items = entries.map(([val, col]) => {{
        const chk = hiddenSet && hiddenSet.has(val) ? "" : "checked";
        return `<label class="pill-check" style="padding:0.12rem 0.45rem;font-size:0.78rem;"><input type="checkbox" class="atom-toggle-cb" value="${{val}}" ${{chk}} /> <span style="display:inline-block;width:14px;height:4px;border-radius:2px;background:${{col}};"></span><span>${{fmtInt(val)}}</span></label>`;
      }}).join("");
      el.innerHTML = `<span style="font-weight:700;color:var(--heading);">${{escHtml(title)}}:</span>${{items}}`;
      if (hiddenSet && onToggle) {{
        el.querySelectorAll(".atom-toggle-cb").forEach(cb => {{
          cb.addEventListener("change", () => {{
            const v = Number(cb.value);
            if (cb.checked) hiddenSet.delete(v);
            else hiddenSet.add(v);
            onToggle();
          }});
        }});
      }}
    }}

    function buildStrongSpec() {{
      const sk = strongSysSel.value;
      const metric = document.getElementById("strong-metric").value;
      const baseMode = document.getElementById("strong-base").value;
      const selModels = new Set([...document.querySelectorAll(".scaling-model-cb:checked")].map(el => el.value));
      const sysStrong = DATA.strong[sk] || {{}};
      const candidateRows = [];

      Object.entries(sysStrong).forEach(([mLabel, sRows]) => {{
        if (!selModels.has(mLabel)) return;
        const mStyle = MODEL_MAP[mLabel] || {{ ls: "-", marker: "o" }};
        const byGrid = new Map();
        sRows.forEach(r => {{
          if (baseMode === "1" && r.base_gpus !== 1) return;
          const k = `${{r.atoms}}|||${{r.rep_label}}`;
          if (!byGrid.has(k)) byGrid.set(k, []);
          byGrid.get(k).push(r);
        }});
        const keys = [...byGrid.keys()].sort((a, b) => Number(a.split("|||")[0]) - Number(b.split("|||")[0]));
        let pickKeys = keys;
        if (keys.length > 5) {{
          const idxs = [0, Math.floor(keys.length * 0.25), Math.floor(keys.length * 0.5), Math.floor(keys.length * 0.75), keys.length - 1];
          pickKeys = [...new Set(idxs)].map(i => keys[i]);
        }}
        pickKeys.forEach(k => {{
          const arr = byGrid.get(k).sort((a, b) => a.gpus - b.gpus);
          const series = `${{mLabel}}: ${{arr[0].rep_label}} (${{arr[0].atoms.toLocaleString()}})`;
          arr.forEach(r => {{
            candidateRows.push({{
              ...r,
              model_label: mLabel,
              series,
              y_val: r[metric],
              dash_key: mStyle.ls || "-",
              shape_val: SHAPE_VL[mStyle.marker] || "circle",
            }});
          }});
        }});
      }});

      const atomColors = viridisMapForValues(candidateRows.map(r => r.atoms));
      const rows = candidateRows.filter(r => !strongHiddenAtoms.has(r.atoms));
      const allGpus = new Set(rows.map(r => r.gpus));
      rows.forEach(r => {{ r.color_val = atomColors[r.atoms] || viridisColor(0.45); }});

      const sortedG = [...allGpus].sort((a, b) => a - b);
      const seriesDomain = [...new Set(rows.map(r => r.series))].sort((a, b) => {{
        const ra = rows.find(r => r.series === a), rb = rows.find(r => r.series === b);
        return (ra.atoms - rb.atoms) || ra.model_label.localeCompare(rb.model_label);
      }});
      const seriesColors = seriesDomain.map(s => rows.find(r => r.series === s).color_val);
      const seriesDashes = seriesDomain.map(s => DASH_VL[rows.find(r => r.series === s).dash_key] || [1, 0]);
      const seriesShapes = seriesDomain.map(s => rows.find(r => r.series === s).shape_val || "circle");
      const shapeBySeries = Object.fromEntries(seriesDomain.map((s, i) => [s, seriesShapes[i]]));
      const yTitle = metric === "efficiency_pct" ? "Parallel Efficiency (%)" : "Speedup (x)";

      const layers = [];
      if (sortedG.length) {{
        layers.push({{
          data: {{ values: sortedG.map(g => ({{ gpus: g, ideal: metric === "efficiency_pct" ? 100 : g }})) }},
          mark: {{ type: "line", strokeDash: [4, 4], strokeWidth: 1.5, color: "#111827" }},
          encoding: {{ x: {{ field: "gpus", type: "quantitative" }}, y: {{ field: "ideal", type: "quantitative" }} }},
        }});
      }}
      layers.push(
        {{
          mark: {{ type: "line", strokeWidth: 2 }},
          encoding: {{
            x: {{ field: "gpus", type: "quantitative", title: "Number of GPUs", axis: {{ values: sortedG, format: "d" }} }},
            y: {{ field: "y_val", type: "quantitative", title: yTitle, scale: {{ zero: true }} }},
            color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: null }},
            strokeDash: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesDashes }}, legend: null }},
            opacity: {{ condition: {{ param: "strong_sel", value: 0.92 }}, value: 0.15 }},
          }},
        }},
        {{
          mark: {{ type: "point", filled: true, size: 68 }},
          params: [
            {{ name: "strong_zoom", select: "interval", bind: "scales" }},
            {{ name: "strong_sel", select: {{ type: "point", fields: ["series"] }}, bind: "legend" }},
          ],
          encoding: {{
            x: {{ field: "gpus", type: "quantitative" }},
            y: {{ field: "y_val", type: "quantitative" }},
            color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: {{ orient: "bottom", columns: 2, title: null }} }},
            shape: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesShapes }}, legend: {{ orient: "bottom", columns: 2, title: null }} }},
            opacity: {{ condition: {{ param: "strong_sel", value: 1.0 }}, value: 0.15 }},
            tooltip: [
              {{ field: "model_label", type: "nominal", title: "Model" }},
              {{ field: "rep_label", type: "nominal", title: "Grid" }},
              {{ field: "atoms", type: "quantitative", title: "Atoms", format: "," }},
              {{ field: "gpus", type: "quantitative", title: "GPUs" }},
              {{ field: "base_gpus", type: "quantitative", title: "Baseline GPUs" }},
              {{ field: "efficiency_pct", type: "quantitative", title: "Efficiency (%)", format: ".1f" }},
              {{ field: "speedup", type: "quantitative", title: "Speedup (x)", format: ".2f" }},
              {{ field: "msteps_per_day", type: "quantitative", title: "Msteps/day", format: ".3f" }},
              {{ field: "ms_per_step", type: "quantitative", title: "ms/step", format: ",.3f" }},
            ],
          }},
        }}
      );

      return {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 360,
        data: {{ values: rows }},
        layer: layers,
        _sortedG: sortedG,
        _yTitle: yTitle,
        _metric: metric,
        _shapeBySeries: shapeBySeries,
        _atomColors: atomColors,
      }};
    }}

    function renderStrong() {{
      const spec = buildStrongSpec();
      renderAtomColorLegend("strong-atom-legend", "Atoms (Viridis)", spec._atomColors, strongHiddenAtoms, renderStrong);
      if (HAS_VEGA) {{
        const cleanSpec = {{ ...spec }};
        delete cleanSpec._sortedG; delete cleanSpec._yTitle; delete cleanSpec._metric; delete cleanSpec._shapeBySeries; delete cleanSpec._atomColors;
        embedVega("chart-strong", cleanSpec);
        return;
      }}
      const grouped = new Map();
      spec.data.values.forEach(r => {{
        if (!grouped.has(r.series)) grouped.set(r.series, []);
        grouped.get(r.series).push(r);
      }});
      const seriesList = [...grouped.entries()].map(([name, arr]) => ({{
        name,
        color: arr[0].color_val,
        dash: DASH_SVG[arr[0].dash_key] || "",
        shape: spec._shapeBySeries[name] || "circle",
        points: arr.map(r => ({{
          x: r.gpus,
          y: r.y_val,
          tip: `<strong>${{escHtml(r.model_label)}} | <code>${{escHtml(r.rep_label)}}</code></strong><br>Atoms: ${{fmtInt(r.atoms)}} | GPUs: ${{r.gpus}} (base ${{r.base_gpus}}G)<br>Efficiency: ${{fmtNum(r.efficiency_pct, 1)}}% | Speedup: ${{fmtNum(r.speedup, 2)}}x<br>Speed: ${{fmtNum(r.msteps_per_day, 3)}} Msteps/day (${{fmtNum(r.ms_per_step, 3)}} ms/step)`,
        }})),
      }}));
      renderSvgScatter("chart-strong", {{
        seriesList,
        xTitle: "Number of GPUs",
        yTitle: spec._yTitle,
        xTickVals: spec._sortedG,
        zeroBase: true,
        height: 360,
        idealLine: spec._sortedG.length ? {{ points: spec._sortedG.map(g => ({{ x: g, y: spec._metric === "efficiency_pct" ? 100 : g }})) }} : null,
      }});
    }}

    function buildWeakSpec() {{
      const sk = weakSysSel.value;
      const metric = document.getElementById("weak-metric").value;
      const baseMode = document.getElementById("weak-base").value;
      const selModels = new Set([...document.querySelectorAll(".scaling-model-cb:checked")].map(el => el.value));
      const sysWeak = DATA.weak[sk] || {{}};
      const candidateRows = [];

      Object.entries(sysWeak).forEach(([mLabel, apgMap]) => {{
        if (!selModels.has(mLabel)) return;
        const mStyle = MODEL_MAP[mLabel] || {{ ls: "-", marker: "o" }};
        let apgs = Object.keys(apgMap).filter(a => baseMode !== "1" || apgMap[a][0].base_gpus === 1).sort((a, b) => Number(a) - Number(b));
        if (apgs.length > 5) {{
          const idxs = [0, Math.floor(apgs.length * 0.25), Math.floor(apgs.length * 0.5), Math.floor(apgs.length * 0.75), apgs.length - 1];
          apgs = [...new Set(idxs)].map(i => apgs[i]);
        }}
        apgs.forEach(apg => {{
          const arr = apgMap[apg];
          const series = `${{mLabel}}: ${{Number(apg).toLocaleString()}}/GPU`;
          arr.forEach(r => {{
            candidateRows.push({{
              ...r,
              model_label: mLabel,
              series,
              y_val: r[metric],
              dash_key: mStyle.ls || "-",
              shape_val: SHAPE_VL[mStyle.marker] || "circle",
            }});
          }});
        }});
      }});

      const apgColors = viridisMapForValues(candidateRows.map(r => r.atoms_per_gpu));
      const rows = candidateRows.filter(r => !weakHiddenApgs.has(r.atoms_per_gpu));
      const allGpus = new Set(rows.map(r => r.gpus));
      rows.forEach(r => {{ r.color_val = apgColors[r.atoms_per_gpu] || viridisColor(0.45); }});

      const sortedG = [...allGpus].sort((a, b) => a - b);
      const seriesDomain = [...new Set(rows.map(r => r.series))].sort((a, b) => {{
        const ra = rows.find(r => r.series === a), rb = rows.find(r => r.series === b);
        return (ra.atoms_per_gpu - rb.atoms_per_gpu) || ra.model_label.localeCompare(rb.model_label);
      }});
      const seriesColors = seriesDomain.map(s => rows.find(r => r.series === s).color_val);
      const seriesDashes = seriesDomain.map(s => DASH_VL[rows.find(r => r.series === s).dash_key] || [1, 0]);
      const seriesShapes = seriesDomain.map(s => rows.find(r => r.series === s).shape_val || "circle");
      const shapeBySeries = Object.fromEntries(seriesDomain.map((s, i) => [s, seriesShapes[i]]));
      const yTitle = metric === "weak_eff_pct"
        ? "Weak-Scaling Efficiency (%)"
        : (metric === "ms_per_step" ? "Time per Step (ms / step)" : "Simulation Speed (million steps / day)");

      const layers = [];
      if (sortedG.length && metric === "weak_eff_pct") {{
        layers.push({{
          data: {{ values: sortedG.map(g => ({{ gpus: g, ideal: 100 }})) }},
          mark: {{ type: "line", strokeDash: [4, 4], strokeWidth: 1.5, color: "#111827" }},
          encoding: {{ x: {{ field: "gpus", type: "quantitative" }}, y: {{ field: "ideal", type: "quantitative" }} }},
        }});
      }}
      layers.push(
        {{
          mark: {{ type: "line", strokeWidth: 2 }},
          encoding: {{
            x: {{ field: "gpus", type: "quantitative", title: "Number of GPUs", axis: {{ values: sortedG, format: "d" }} }},
            y: {{ field: "y_val", type: "quantitative", title: yTitle, scale: {{ zero: true }} }},
            color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: null }},
            strokeDash: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesDashes }}, legend: null }},
            opacity: {{ condition: {{ param: "weak_sel", value: 0.92 }}, value: 0.15 }},
          }},
        }},
        {{
          mark: {{ type: "point", filled: true, size: 68 }},
          params: [
            {{ name: "weak_zoom", select: "interval", bind: "scales" }},
            {{ name: "weak_sel", select: {{ type: "point", fields: ["series"] }}, bind: "legend" }},
          ],
          encoding: {{
            x: {{ field: "gpus", type: "quantitative" }},
            y: {{ field: "y_val", type: "quantitative" }},
            color: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesColors }}, legend: {{ orient: "bottom", columns: 2, title: null }} }},
            shape: {{ field: "series", type: "nominal", scale: {{ domain: seriesDomain, range: seriesShapes }}, legend: {{ orient: "bottom", columns: 2, title: null }} }},
            opacity: {{ condition: {{ param: "weak_sel", value: 1.0 }}, value: 0.15 }},
            tooltip: [
              {{ field: "model_label", type: "nominal", title: "Model" }},
              {{ field: "atoms_per_gpu", type: "quantitative", title: "Atoms/GPU", format: "," }},
              {{ field: "rep_label", type: "nominal", title: "Grid" }},
              {{ field: "atoms", type: "quantitative", title: "Total Atoms", format: "," }},
              {{ field: "gpus", type: "quantitative", title: "GPUs" }},
              {{ field: "weak_eff_pct", type: "quantitative", title: "Weak Eff (%)", format: ".1f" }},
              {{ field: "msteps_per_day", type: "quantitative", title: "Msteps/day", format: ".3f" }},
              {{ field: "ms_per_step", type: "quantitative", title: "ms/step", format: ",.3f" }},
              {{ field: "katom_step_per_s", type: "quantitative", title: "katom-step/s", format: ",.1f" }},
            ],
          }},
        }}
      );

      return {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 360,
        data: {{ values: rows }},
        layer: layers,
        _sortedG: sortedG,
        _yTitle: yTitle,
        _metric: metric,
        _shapeBySeries: shapeBySeries,
        _apgColors: apgColors,
      }};
    }}

    function renderWeak() {{
      const spec = buildWeakSpec();
      renderAtomColorLegend("weak-atom-legend", "Atoms / GPU (Viridis)", spec._apgColors, weakHiddenApgs, renderWeak);
      if (HAS_VEGA) {{
        const cleanSpec = {{ ...spec }};
        delete cleanSpec._sortedG; delete cleanSpec._yTitle; delete cleanSpec._metric; delete cleanSpec._shapeBySeries; delete cleanSpec._apgColors;
        embedVega("chart-weak", cleanSpec);
        return;
      }}
      const grouped = new Map();
      spec.data.values.forEach(r => {{
        if (!grouped.has(r.series)) grouped.set(r.series, []);
        grouped.get(r.series).push(r);
      }});
      const seriesList = [...grouped.entries()].map(([name, arr]) => ({{
        name,
        color: arr[0].color_val,
        dash: DASH_SVG[arr[0].dash_key] || "",
        shape: spec._shapeBySeries[name] || "circle",
        points: arr.map(r => ({{
          x: r.gpus,
          y: r.y_val,
          tip: `<strong>${{escHtml(r.model_label)}} | ${{fmtInt(r.atoms_per_gpu)}} atoms/GPU</strong><br>GPUs: ${{r.gpus}} (<code>${{escHtml(r.rep_label)}}</code>, ${{fmtInt(r.atoms)}} atoms)<br>Weak Eff: ${{fmtNum(r.weak_eff_pct, 1)}}%<br>Speed: ${{fmtNum(r.msteps_per_day, 3)}} Msteps/day (${{fmtNum(r.ms_per_step, 3)}} ms/step)`,
        }})),
      }}));
      renderSvgScatter("chart-weak", {{
        seriesList,
        xTitle: "Number of GPUs",
        yTitle: spec._yTitle,
        xTickVals: spec._sortedG,
        zeroBase: true,
        height: 360,
        idealLine: (spec._sortedG.length && spec._metric === "weak_eff_pct") ? {{ points: spec._sortedG.map(g => ({{ x: g, y: 100 }})) }} : null,
      }});
    }}

    strongSysSel.addEventListener("change", () => {{ strongHiddenAtoms.clear(); renderStrong(); }});
    document.getElementById("strong-base").addEventListener("change", () => {{ strongHiddenAtoms.clear(); renderStrong(); }});
    document.getElementById("strong-metric").addEventListener("change", renderStrong);
    weakSysSel.addEventListener("change", () => {{ weakHiddenApgs.clear(); renderWeak(); }});
    document.getElementById("weak-base").addEventListener("change", () => {{ weakHiddenApgs.clear(); renderWeak(); }});
    document.getElementById("weak-metric").addEventListener("change", renderWeak);
    document.querySelectorAll(".scaling-model-cb").forEach(el => el.addEventListener("change", () => {{ renderStrong(); renderWeak(); }}));

    // Per-System Tabs (one graph pair per model)
    const sysTabsDiv = document.getElementById("sys-tabs");
    let activeSysTab = DATA.systems[0]?.key || "";
    DATA.systems.forEach((s, idx) => {{
      const btn = document.createElement("button");
      btn.className = "tab-btn" + (idx === 0 ? " active" : "");
      btn.textContent = s.label;
      btn.addEventListener("click", () => {{
        document.querySelectorAll("#sys-tabs .tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeSysTab = s.key;
        renderSystemTab();
      }});
      sysTabsDiv.appendChild(btn);
    }});

    function buildSystemModelSpecs(sk, m) {{
      const rows = DATA.runs
        .filter(r => r.system_key === sk && r.model_label === m.label && r.status === "completed")
        .filter(r => r.atoms > 0 && r.msteps_per_day > 0 && r.atoms_per_gpu > 0)
        .sort((a, b) => a.gpus - b.gpus || a.atoms - b.atoms)
        .map(r => ({{ ...r, gpu_label: `${{r.gpus}}G` }}));
      const mGpus = [...new Set(rows.map(r => r.gpus))].sort((a, b) => a - b);
      const gpuDomain = mGpus.map(g => `${{g}}G`);
      const gpuColors = mGpus.map((_, i) => GPU_PALETTE[i % GPU_PALETTE.length]);
      const gpuShapes = mGpus.map((_, i) => SHAPE_PALETTE[(i + Math.floor(i / GPU_PALETTE.length)) % SHAPE_PALETTE.length]);
      const tooltipFields = [
        {{ field: "model_label", type: "nominal", title: "Model" }},
        {{ field: "gpu_label", type: "nominal", title: "GPUs" }},
        {{ field: "rep_label", type: "nominal", title: "Grid" }},
        {{ field: "atoms", type: "quantitative", title: "Atoms", format: "," }},
        {{ field: "atoms_per_gpu", type: "quantitative", title: "Atoms/GPU", format: ",.0f" }},
        {{ field: "msteps_per_day", type: "quantitative", title: "Msteps/day", format: ".3f" }},
        {{ field: "timesteps_per_s", type: "quantitative", title: "Steps/s", format: ",.2f" }},
        {{ field: "ms_per_step", type: "quantitative", title: "ms/step", format: ",.3f" }},
        {{ field: "katom_step_per_s", type: "quantitative", title: "katom-step/s", format: ",.1f" }},
        {{ field: "katom_step_per_s_per_gpu", type: "quantitative", title: "katom-s/GPU", format: ",.1f" }},
        {{ field: "mem_mb_per_rank", type: "quantitative", title: "Mem/Rank (MB)", format: ",.1f" }},
      ];

      const speedSpec = {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 350,
        title: `${{m.label}} — Speed vs. System Size`,
        data: {{ values: rows }},
        layer: [
          {{
            mark: {{ type: "line", strokeWidth: 2 }},
            encoding: {{
              x: {{ field: "atoms", type: "quantitative", title: "Number of Atoms", scale: {{ type: "log" }} }},
              y: {{ field: "msteps_per_day", type: "quantitative", title: "Simulation Speed (million steps / day)", scale: {{ type: "log" }} }},
              color: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuColors }}, legend: null }},
              order: {{ field: "atoms", type: "quantitative" }},
              opacity: {{ condition: {{ param: "gpu_sel", value: 0.92 }}, value: 0.14 }},
            }},
          }},
          {{
            mark: {{ type: "point", filled: true, size: 62 }},
            params: [
              {{ name: "sp_zoom", select: "interval", bind: "scales" }},
              {{ name: "gpu_sel", select: {{ type: "point", fields: ["gpu_label"] }}, bind: "legend" }},
            ],
            encoding: {{
              x: {{ field: "atoms", type: "quantitative", scale: {{ type: "log" }} }},
              y: {{ field: "msteps_per_day", type: "quantitative", scale: {{ type: "log" }} }},
              color: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuColors }}, legend: {{ orient: "top", title: null }} }},
              shape: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuShapes }}, legend: {{ orient: "top", title: null }} }},
              opacity: {{ condition: {{ param: "gpu_sel", value: 1.0 }}, value: 0.15 }},
              tooltip: tooltipFields,
            }},
          }},
        ],
      }};

      const satSpec = {{
        $schema: VL_SCHEMA,
        width: "container",
        height: 350,
        title: `${{m.label}} — Per-GPU Throughput Saturation`,
        data: {{ values: rows }},
        layer: [
          {{
            mark: {{ type: "line", strokeWidth: 2 }},
            encoding: {{
              x: {{ field: "atoms_per_gpu", type: "quantitative", title: "Atoms / GPU", scale: {{ type: "log" }} }},
              y: {{ field: "katom_step_per_s_per_gpu", type: "quantitative", title: "Per-GPU Throughput (katom-step / s / GPU)", scale: {{ zero: true }} }},
              color: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuColors }}, legend: null }},
              order: {{ field: "atoms_per_gpu", type: "quantitative" }},
              opacity: {{ condition: {{ param: "sat_sel", value: 0.92 }}, value: 0.14 }},
            }},
          }},
          {{
            mark: {{ type: "point", filled: true, size: 62 }},
            params: [
              {{ name: "sat_zoom", select: "interval", bind: "scales" }},
              {{ name: "sat_sel", select: {{ type: "point", fields: ["gpu_label"] }}, bind: "legend" }},
            ],
            encoding: {{
              x: {{ field: "atoms_per_gpu", type: "quantitative", scale: {{ type: "log" }} }},
              y: {{ field: "katom_step_per_s_per_gpu", type: "quantitative", scale: {{ zero: true }} }},
              color: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuColors }}, legend: {{ orient: "top", title: null }} }},
              shape: {{ field: "gpu_label", type: "nominal", scale: {{ domain: gpuDomain, range: gpuShapes }}, legend: {{ orient: "top", title: null }} }},
              opacity: {{ condition: {{ param: "sat_sel", value: 1.0 }}, value: 0.15 }},
              tooltip: tooltipFields,
            }},
          }},
        ],
      }};

      return {{ rows, mGpus, gpuShapes, speedSpec, satSpec }};
    }}

    function renderSystemTab() {{
      const sk = activeSysTab;
      if (!sk) return;
      const container = document.getElementById("sys-models-charts");
      container.innerHTML = "";

      DATA.models.forEach(m => {{
        const {{ rows, mGpus, gpuShapes, speedSpec, satSpec }} = buildSystemModelSpecs(sk, m);
        if (!rows.length) return;

        const heading = document.createElement("h3");
        heading.textContent = `${{SYS_MAP[sk]?.label || sk}} — ${{m.label}}`;
        container.appendChild(heading);

        const plotKey = `sys_${{sk}}_${{m.slug}}`;
        const grid = document.createElement("div");
        grid.className = "chart-grid-2";
        const speedDiv = document.createElement("div");
        speedDiv.className = "chart-box";
        speedDiv.id = `chart-${{plotKey}}-speed`;
        const satDiv = document.createElement("div");
        satDiv.className = "chart-box";
        satDiv.id = `chart-${{plotKey}}-sat`;
        grid.appendChild(speedDiv);
        grid.appendChild(satDiv);
        container.appendChild(grid);

        if (HAS_VEGA) {{
          embedVega(speedDiv.id, speedSpec);
          embedVega(satDiv.id, satSpec);
        }} else {{
          const speedSeries = mGpus.map((g, gIdx) => {{
            const sub = rows.filter(r => r.gpus === g).sort((a, b) => a.atoms - b.atoms);
            return {{
              name: `${{g}}G`,
              color: GPU_PALETTE[gIdx % GPU_PALETTE.length],
              shape: gpuShapes[gIdx] || "circle",
              points: sub.map(r => ({{
                x: r.atoms,
                y: r.msteps_per_day,
                tip: `<strong>${{escHtml(m.label)}} (${{g}}G)</strong><br>Grid: <code>${{escHtml(r.rep_label)}}</code> (${{fmtInt(r.atoms)}} atoms)<br>Speed: ${{fmtNum(r.msteps_per_day, 3)}} Msteps/day (${{fmtNum(r.ms_per_step, 3)}} ms/step)<br>Throughput: ${{fmtNum(r.katom_step_per_s, 1)}} katom-step/s<br>Mem/Rank: ${{fmtNum(r.mem_mb_per_rank, 1)}} MB`,
              }})),
            }};
          }});
          const satSeries = mGpus.map((g, gIdx) => {{
            const sub = rows.filter(r => r.gpus === g).sort((a, b) => a.atoms_per_gpu - b.atoms_per_gpu);
            return {{
              name: `${{g}}G`,
              color: GPU_PALETTE[gIdx % GPU_PALETTE.length],
              shape: gpuShapes[gIdx] || "circle",
              points: sub.map(r => ({{
                x: r.atoms_per_gpu,
                y: r.katom_step_per_s_per_gpu,
                tip: `<strong>${{escHtml(m.label)}} (${{g}}G)</strong><br>Grid: <code>${{escHtml(r.rep_label)}}</code> (${{fmtInt(r.atoms)}} atoms)<br>Atoms/GPU: ${{fmtNum(r.atoms_per_gpu, 0)}}<br>Throughput/GPU: ${{fmtNum(r.katom_step_per_s_per_gpu, 1)}} katom-step/s`,
              }})),
            }};
          }});
          renderSvgScatter(speedDiv.id, {{
            seriesList: speedSeries,
            title: `${{m.label}} — Speed vs. System Size`,
            xTitle: "Number of Atoms",
            yTitle: "Simulation Speed (million steps / day)",
            xType: "log",
            yType: "log",
            height: 360,
          }});
          renderSvgScatter(satDiv.id, {{
            seriesList: satSeries,
            title: `${{m.label}} — Per-GPU Throughput Saturation`,
            xTitle: "Atoms / GPU",
            yTitle: "Per-GPU Throughput (katom-step / s / GPU)",
            xType: "log",
            yType: "linear",
            zeroBase: true,
            height: 360,
          }});
        }}
      }});
    }}

    // Searchable & Sortable Full Run Table
    const tblSys = document.getElementById("tbl-sys");
    const tblModel = document.getElementById("tbl-model");
    const tblGpu = document.getElementById("tbl-gpu");
    const tblStatus = document.getElementById("tbl-status");
    const tblSearch = document.getElementById("tbl-search");

    DATA.systems.forEach(s => {{ const o = document.createElement("option"); o.value = s.key; o.textContent = s.label; tblSys.appendChild(o); }});
    DATA.models.forEach(m => {{ const o = document.createElement("option"); o.value = m.label; o.textContent = m.label; tblModel.appendChild(o); }});
    [...new Set(DATA.runs.map(r => r.gpus))].sort((a, b) => a - b).forEach(g => {{ const o = document.createElement("option"); o.value = String(g); o.textContent = `${{g}}G`; tblGpu.appendChild(o); }});
    [...new Set(DATA.runs.map(r => r.status))].sort().forEach(st => {{ const o = document.createElement("option"); o.value = st; o.textContent = st; tblStatus.appendChild(o); }});

    let sortCol = "atoms";
    let sortAsc = true;

    function renderRunTable() {{
      const fSys = tblSys.value;
      const fMod = tblModel.value;
      const fGpu = tblGpu.value;
      const fSt = tblStatus.value;
      const q = tblSearch.value.trim().toLowerCase();

      const filtered = DATA.runs.filter(r => {{
        if (fSys !== "ALL" && r.system_key !== fSys) return false;
        if (fMod !== "ALL" && r.model_label !== fMod) return false;
        if (fGpu !== "ALL" && String(r.gpus) !== fGpu) return false;
        if (fSt !== "ALL" && r.status !== fSt) return false;
        if (q) {{
          const hay = `${{r.system_label}} ${{r.model_label}} ${{r.rep_label}} ${{r.filename}} ${{r.error_msg}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      filtered.sort((a, b) => {{
        const va = a[sortCol], vb = b[sortCol];
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        if (typeof va === "number" && typeof vb === "number") return sortAsc ? va - vb : vb - va;
        return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
      }});

      document.getElementById("runs-count").textContent = `(showing ${{filtered.length}} of ${{DATA.runs.length}})`;
      const tbody = document.getElementById("runs-tbody");
      tbody.innerHTML = filtered.map(r => {{
        const stCls = r.status === "completed" ? "st-completed" : "st-other";
        return `<tr>
          <td>${{escHtml(r.system_label)}}</td>
          <td>${{escHtml(r.model_label)}}</td>
          <td><code>${{escHtml(r.rep_label)}}</code></td>
          <td class="num">${{fmtInt(r.atoms)}}</td>
          <td class="num">${{r.gpus}}</td>
          <td class="num">${{r.nodes}}</td>
          <td><span class="status-badge ${{stCls}}">${{escHtml(r.status)}}</span></td>
          <td class="num">${{fmtNum(r.loop_time_s, 2)}}</td>
          <td class="num">${{fmtNum(r.timesteps_per_s, 2)}}</td>
          <td class="num">${{fmtNum(r.ms_per_step, 3)}}</td>
          <td class="num">${{fmtNum(r.msteps_per_day, 3)}}</td>
          <td class="num">${{fmtNum(r.katom_step_per_s, 1)}}</td>
          <td class="num">${{fmtNum(r.katom_step_per_s_per_gpu, 1)}}</td>
          <td class="num">${{fmtNum(r.mem_mb_per_rank, 1)}}</td>
          <td>${{escHtml(r.wall_time || "—")}}</td>
          <td><code>${{escHtml(r.filename)}}</code></td>
        </tr>`;
      }}).join("");
    }}

    document.querySelectorAll("#runs-table th.sortable").forEach(th => {{
      th.addEventListener("click", () => {{
        const col = th.dataset.col;
        if (sortCol === col) sortAsc = !sortAsc;
        else {{ sortCol = col; sortAsc = true; }}
        renderRunTable();
      }});
    }});
    [tblSys, tblModel, tblGpu, tblStatus].forEach(el => el.addEventListener("change", renderRunTable));
    tblSearch.addEventListener("input", renderRunTable);

    document.querySelectorAll("details.script-box .copy-btn").forEach(btn => {{
      btn.addEventListener("click", evt => {{
        evt.preventDefault();
        evt.stopPropagation();
        const box = btn.closest("details.script-box");
        const codeEl = box ? box.querySelector("pre.script-code code") : null;
        if (!codeEl) return;
        const txt = codeEl.textContent || "";
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(txt).then(() => {{
            btn.textContent = "Copied!";
            setTimeout(() => {{ btn.textContent = "Copy"; }}, 1400);
          }}).catch(() => {{}});
        }}
      }});
    }});

    if (!HAS_VEGA) {{
      document.getElementById("offline-banner").style.display = "block";
    }}
    window.__BENCH_REPORT__ = {{
      DATA,
      buildExplorerSpec,
      buildBarsSpec,
      buildStrongSpec,
      buildWeakSpec,
      buildSystemModelSpecs,
      renderSvgScatter,
      renderSvgBars,
    }};
    renderExplorer();
    renderBars();
    renderStrong();
    renderWeak();
    renderSystemTab();
    renderRunTable();
  }})();
  </script>
</body>
</html>
"""
    html_path = out_path or (out_dir / "report.html")
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path


def write_pages_index(pages_dir: Path) -> Path:
    """Build docs/index.html and .nojekyll from published <machine>/index.html reports."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    (pages_dir / ".nojekyll").write_text("", encoding="utf-8")

    esc = html.escape
    cards_html: list[str] = []

    for report_file in sorted(pages_dir.glob("*/index.html")):
        raw = report_file.read_text(encoding="utf-8", errors="ignore")
        match = re.search(
            r'<script id="benchmark-data" type="application/json">(.*?)</script>',
            raw,
            re.S,
        )
        if not match:
            continue
        data = json.loads(match.group(1).replace("<\\/", "</"))
        machine = data.get("machine", {})
        m_key = machine.get("key") or report_file.parent.name
        m_title = machine.get("title") or m_key
        gpus_per_node = machine.get("gpus_per_node") or "?"
        gpu_spec = machine.get("gpu_spec") or f"{gpus_per_node} GPUs/node"
        captured_at = machine.get("captured_at") or ""

        sys_labels = [s.get("label", "") for s in data.get("systems", []) if s.get("label")]
        model_labels = [m.get("label", "") for m in data.get("models", []) if m.get("label")]
        gpu_counts = sorted(data.get("gpu_counts", []))
        runs = data.get("runs", [])
        completed_runs = sum(1 for r in runs if r.get("status") == "completed")

        stats = data.get("series_stats", [])
        peak_stat = max(stats, key=lambda s: s.get("peak_katom_s") or 0.0) if stats else None
        if peak_stat and peak_stat.get("peak_katom_s"):
            peak_text = (
                f"{peak_stat['peak_katom_s']:,.1f} katom-step/s "
                f"({peak_stat.get('system_label', '?')} / {peak_stat.get('model_label', '?')} @ {peak_stat.get('peak_gpus', '?')}G)"
            )
        else:
            peak_text = "—"

        gpu_range = f"{', '.join(str(g) + 'G' for g in gpu_counts)}" if gpu_counts else f"{gpus_per_node} GPUs/node"
        cap_line = f"<div class='meta-row'><span>Hardware Captured</span><span>{esc(captured_at)}</span></div>" if captured_at else ""

        cards_html.append(
            f"""      <article class="card">
        <div class="card-head">
          <h2>{esc(m_title)}</h2>
          <span class="badge">{esc(gpu_spec)}</span>
        </div>
        <div class="meta-list">
          <div class="meta-row"><span>Systems ({len(sys_labels)})</span><span>{esc(', '.join(sys_labels) or '—')}</span></div>
          <div class="meta-row"><span>Models ({len(model_labels)})</span><span>{esc(', '.join(model_labels) or '—')}</span></div>
          <div class="meta-row"><span>GPU Scaling</span><span>{esc(gpu_range)}</span></div>
          <div class="meta-row"><span>Completed Runs</span><span>{completed_runs:,} / {len(runs):,}</span></div>
          <div class="meta-row"><span>Peak Throughput</span><span><strong>{esc(peak_text)}</strong></span></div>
          {cap_line}
        </div>
        <a class="cta" href="./{esc(m_key)}/">Open Interactive Report &rarr;</a>
      </article>"""
        )

    cards_body = "\n".join(cards_html) if cards_html else '<p class="empty">No published reports found yet.</p>'
    index_html = f"""<!DOCTYPE html>
<html lang="en" data-bs-theme="light" data-report-theme="blue">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MACE / LAMMPS-Symmetrix Interactive Benchmark Reports</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" crossorigin="anonymous" />
  <style>
    :root,
    [data-report-theme="blue"] {{
      --bs-primary: #0d6efd;
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #1b2430;
      --heading: #0f172a;
      --muted: #5b6778;
      --border: #dfe5ee;
      --accent: #0d6efd;
      --accent-hover: #0b5ed7;
      --accent-soft: #e7f1ff;
      --hero-bg: linear-gradient(135deg, #0f172a 0%, #0d6efd 135%);
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
      --bs-body-bg: var(--bg);
      --bs-body-color: var(--text);
      --bs-border-color: var(--border);
      --bs-heading-color: var(--heading);
      --bs-link-color: var(--accent);
      --bs-code-color: var(--accent);
    }}
    [data-report-theme="indigo"] {{
      --bs-primary: #6610f2;
      --bg: #f6f5fc;
      --card: #ffffff;
      --text: #1e1b2e;
      --heading: #161130;
      --muted: #5f5b78;
      --border: #e2ddf2;
      --accent: #6610f2;
      --accent-hover: #520dc2;
      --accent-soft: #f0e7ff;
      --hero-bg: linear-gradient(135deg, #1a103d 0%, #6610f2 135%);
    }}
    [data-report-theme="teal"] {{
      --bs-primary: #0d9488;
      --bg: #f3f9f8;
      --card: #ffffff;
      --text: #162624;
      --heading: #0c1f1d;
      --muted: #526a67;
      --border: #d5e7e4;
      --accent: #0d9488;
      --accent-hover: #0f766e;
      --accent-soft: #e6f7f5;
      --hero-bg: linear-gradient(135deg, #0b2926 0%, #0d9488 135%);
    }}
    [data-report-theme="amber"] {{
      --bs-primary: #d97706;
      --bg: #faf7f2;
      --card: #ffffff;
      --text: #272018;
      --heading: #1c150e;
      --muted: #6e6254;
      --border: #eadfce;
      --accent: #d97706;
      --accent-hover: #b45309;
      --accent-soft: #fef3c7;
      --hero-bg: linear-gradient(135deg, #291d12 0%, #b45309 135%);
    }}
    [data-report-theme="dark"] {{
      --bs-primary: #6ea8fe;
      --bg: #0f172a;
      --card: #1e293b;
      --text: #e2e8f0;
      --heading: #f8fafc;
      --muted: #94a3b8;
      --border: #334155;
      --accent: #6ea8fe;
      --accent-hover: #3d8bfd;
      --accent-soft: rgba(110, 168, 254, 0.16);
      --hero-bg: linear-gradient(135deg, #020617 0%, #1e3a8a 125%);
      --shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      --bs-body-bg: var(--bg);
      --bs-body-color: var(--text);
      --bs-border-color: var(--border);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header.hero {{
      background: var(--hero-bg);
      color: #ffffff;
      padding: 2.2rem 2rem;
      border-bottom: 4px solid var(--accent);
    }}
    header.hero .inner {{
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }}
    .theme-switcher {{
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      font-size: 0.85rem;
      font-weight: 600;
      color: #e2e8f0;
    }}
    .theme-switcher select {{
      padding: 0.28rem 0.55rem;
      border-radius: 6px;
      border: 1px solid rgba(255, 255, 255, 0.25);
      background: rgba(15, 23, 42, 0.55);
      color: #ffffff;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }}
    header.hero h1 {{
      margin: 0 0 0.45rem;
      font-size: 1.7rem;
      font-weight: 700;
    }}
    header.hero p {{
      margin: 0;
      color: #cbd5e1;
      font-size: 0.98rem;
    }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 1.75rem 1.5rem 3rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1.25rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem 1.35rem;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
      gap: 0.95rem;
    }}
    .card-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.65rem;
    }}
    .card-head h2 {{
      margin: 0;
      font-size: 1.25rem;
      color: var(--heading);
    }}
    .badge {{
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 0.8rem;
      font-weight: 600;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
    }}
    .meta-list {{
      display: flex;
      flex-direction: column;
      gap: 0.42rem;
      font-size: 0.9rem;
    }}
    .meta-row {{
      display: flex;
      justify-content: space-between;
      gap: 1rem;
      border-bottom: 1px dashed var(--border);
      padding-bottom: 0.3rem;
    }}
    .meta-row > span:first-child {{
      color: var(--muted);
      font-weight: 600;
      white-space: nowrap;
    }}
    .meta-row > span:last-child {{
      text-align: right;
    }}
    .cta {{
      margin-top: auto;
      display: inline-block;
      text-align: center;
      background: var(--accent);
      color: #ffffff;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.92rem;
      padding: 0.58rem 1rem;
      border-radius: 7px;
      transition: background 0.15s ease;
    }}
    .cta:hover {{ background: var(--accent-hover); }}
    footer {{
      margin-top: 2.25rem;
      padding-top: 1rem;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.86rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.5rem;
    }}
    footer a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }}
    footer a:hover {{ text-decoration: underline; }}
    .empty {{ color: var(--muted); }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="inner">
      <div>
        <h1>MACE / LAMMPS-Symmetrix Benchmark Reports</h1>
        <p>Interactive Kokkos + Symmetrix multi-GPU scaling &amp; throughput reports across HPC clusters</p>
      </div>
      <div class="theme-switcher">
        <label for="idx-theme-select">Theme:</label>
        <select id="idx-theme-select" class="form-select form-select-sm" aria-label="Color theme">
          <option value="blue">Bootstrap Blue</option>
          <option value="indigo">Indigo</option>
          <option value="teal">Teal</option>
          <option value="amber">Amber</option>
          <option value="dark">Dark Slate</option>
        </select>
      </div>
    </div>
  </header>
  <main>
    <div class="grid">
{cards_body}
    </div>
    <footer>
      <span>Generated by <code>scripts/machine_report.py</code></span>
      <a href="https://github.com/ddmms/benchmarks">Repository: ddmms/benchmarks</a>
    </footer>
  </main>
  <script>
  (function() {{
    const KEY = "mace-bench-theme";
    const sel = document.getElementById("idx-theme-select");
    function updateLinks(chosen) {{
      document.querySelectorAll("a.cta[href]").forEach(a => {{
        const base = (a.getAttribute("href") || "").split("?")[0];
        if (base) a.setAttribute("href", `${{base}}?theme=${{encodeURIComponent(chosen)}}`);
      }});
    }}
    function apply(t) {{
      const valid = new Set(["blue", "indigo", "teal", "amber", "dark"]);
      const chosen = valid.has(t) ? t : "blue";
      document.documentElement.setAttribute("data-report-theme", chosen);
      document.documentElement.setAttribute("data-bs-theme", chosen === "dark" ? "dark" : "light");
      if (sel && sel.value !== chosen) sel.value = chosen;
      updateLinks(chosen);
      try {{ localStorage.setItem(KEY, chosen); }} catch (_) {{}}
    }}
    let initial = "";
    try {{ initial = new URLSearchParams(window.location.search).get("theme") || ""; }} catch (_) {{}}
    if (!initial) {{
      try {{ initial = localStorage.getItem(KEY) || ""; }} catch (_) {{}}
    }}
    if (initial) apply(initial);
    if (sel) sel.addEventListener("change", () => apply(sel.value));
  }})();
  </script>
</body>
</html>
"""
    index_path = pages_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-discover benchmark runs & hardware.info for a machine directory and build a comprehensive report."
    )
    parser.add_argument(
        "machine_dir",
        nargs="?",
        type=Path,
        help="Machine directory (e.g. mary-coombs or scarf).",
    )
    parser.add_argument(
        "--dir",
        dest="machine_dir_opt",
        type=Path,
        help="Alternative flag for machine directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory for CSVs, plots, summary.md, and report.qmd/.pdf (default: <machine_dir>/report).",
    )
    parser.add_argument(
        "--pattern",
        default="log-*",
        help="Glob pattern for log files inside each run directory (default: 'log-*').",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=None,
        help="Override GPUs per node (default: auto-detected from hardware.info or machine .env).",
    )
    parser.add_argument(
        "--render-pdf",
        action="store_true",
        help="Render report.qmd to PDF via Typst using `quarto render`.",
    )
    parser.add_argument(
        "--render-html",
        "--html",
        dest="render_html",
        action="store_true",
        help="Export an interactive HTML report (report.html) using Vega-Lite (Altair engine) with offline SVG fallback.",
    )
    parser.add_argument(
        "--offline-charts",
        action="store_true",
        help="Omit external Vega-Lite CDN scripts in report.html and use the built-in zero-dependency interactive SVG engine.",
    )
    parser.add_argument(
        "--all-grids",
        action="store_true",
        help="Include all discovered log-* grids instead of pruning to templates/systems/*/system.env.",
    )
    parser.add_argument(
        "--publish-pages",
        nargs="?",
        const=Path("docs"),
        default=None,
        type=Path,
        help="Publish standalone HTML report to a GitHub Pages directory (default: docs/), writing <dir>/<machine>/index.html, <dir>/index.html, and <dir>/.nojekyll.",
    )
    args = parser.parse_args()

    machine_dir = args.machine_dir_opt or args.machine_dir
    if machine_dir is None:
        parser.error("Provide a machine directory positionally or via --dir (e.g. mary-coombs)")
    if not machine_dir.is_dir():
        raise SystemExit(f"Machine directory does not exist: {machine_dir}")

    out_dir = args.out_dir or (machine_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    hw, gpus_per_node, records = discover_and_parse(
        machine_dir, args.pattern, args.gpus_per_node
    )
    if not args.all_grids:
        before_n = len(records)
        records = filter_records_to_template_grids(records)
        if len(records) != before_n:
            print(f"Pruned grids to templates/systems/*/system.env: {before_n} -> {len(records)} runs")
    series_stats = compute_series_stats(records)
    comp_rows = build_model_comparison(records)
    scripts_bundle = collect_machine_scripts(
        machine_dir, hw, sorted({r.run_dir for r in records})
    )

    all_csv = out_dir / "all_runs.csv"
    comp_csv = out_dir / "model_comparison.csv"
    md_path = out_dir / "summary.md"
    qmd_path = out_dir / "report.qmd"

    write_all_runs_csv(records, all_csv)
    write_model_comparison_csv(comp_rows, comp_csv)
    plot_paths = make_plots(hw, gpus_per_node, records, series_stats, plots_dir)

    md_lines = _build_report_lines(
        hw, gpus_per_node, records, series_stats, comp_rows, plot_paths, out_dir, for_quarto=False, scripts_bundle=scripts_bundle
    )
    md_path.write_text("\n".join(md_lines))

    qmd_lines = _build_report_lines(
        hw, gpus_per_node, records, series_stats, comp_rows, plot_paths, out_dir, for_quarto=True, scripts_bundle=scripts_bundle
    )
    qmd_path.write_text("\n".join(qmd_lines))

    print(
        f"Machine '{hw.machine_title}': parsed {len(records)} unique runs across "
        f"{len(ordered_systems(records))} systems and {len(ordered_models(records))} models "
        f"(gpus/node={gpus_per_node})."
    )
    if hw.hardware_info_path:
        print(f"  Hardware: {hw.hardware_info_path}")
    print(f"  All runs CSV:   {all_csv}")
    print(f"  Comparison CSV: {comp_csv}")
    print(f"  Markdown:       {md_path}")
    print(f"  Quarto:         {qmd_path}")
    for p in plot_paths:
        print(f"  Plot:           {p}")

    if args.render_html:
        html_path = write_interactive_html(
            hw,
            gpus_per_node,
            records,
            series_stats,
            comp_rows,
            plot_paths,
            out_dir,
            offline_charts=args.offline_charts,
            scripts_bundle=scripts_bundle,
        )
        print(f"  HTML:           {html_path}")

    if args.publish_pages is not None:
        pages_dir = args.publish_pages
        pages_report = write_interactive_html(
            hw,
            gpus_per_node,
            records,
            series_stats,
            comp_rows,
            plot_paths,
            out_dir,
            offline_charts=args.offline_charts,
            out_path=pages_dir / hw.machine_key / "index.html",
            back_href="../",
            scripts_bundle=scripts_bundle,
        )
        pages_index = write_pages_index(pages_dir)
        print(f"  Pages HTML:     {pages_report}")
        print(f"  Pages Index:    {pages_index}")

    if args.render_pdf:
        quarto_bin = shutil.which("quarto")
        if not quarto_bin:
            raise SystemExit("`quarto` not found on PATH; cannot render PDF.")
        cmd = [quarto_bin, "render", str(qmd_path), "--to", "typst"]
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"  PDF:            {qmd_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
