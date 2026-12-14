#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""Parse LAMMPS-Kokkos Symmetrix MACE water benchmark logs and generate
summary tables (CSV & Markdown) and scalability graphs.

Re-run anytime new ``log-*`` files are added:
    python analyze_logs.py
    # or with uv:
    uv run analyze_logs.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import shutil
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

DEFAULT_GPUS_PER_NODE = 4


@dataclass
class RunRecord:
    filename: str
    status: str  # "completed", "eq_only", "oom", "error", "incomplete"
    error_msg: str
    model: str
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
    used_phase: str  # "prod", "eq", "none"
    loop_time_s: Optional[float]
    ns_per_day: Optional[float]
    hours_per_ns: Optional[float]
    timesteps_per_s: Optional[float]
    katom_step_per_s: Optional[float]
    katom_step_per_s_per_gpu: Optional[float]
    pair_pct: Optional[float]
    neigh_pct: Optional[float]
    comm_pct: Optional[float]
    output_pct: Optional[float]
    modify_pct: Optional[float]
    other_pct: Optional[float]
    mem_mb_per_rank: Optional[float]
    wall_time: str
    mtime: float


def _to_katom_step_s(value: float, unit: str) -> float:
    unit_l = unit.lower()
    if unit_l.startswith("matom"):
        return value * 1000.0
    if unit_l.startswith("gatom"):
        return value * 1e6
    if unit_l.startswith("katom"):
        return value
    # plain atom-step/s
    return value / 1000.0


def _is_oom_error(error_msg: str) -> bool:
    msg = error_msg.lower()
    return (
        "out of device memory" in msg
        or "failed to allocate" in msg
        or "cudaerrormemoryallocation" in msg
    )


def parse_log(path: Path, default_gpus_per_node: int = DEFAULT_GPUS_PER_NODE) -> RunRecord:
    text = path.read_text(errors="replace")
    fname = path.name
    mtime = path.stat().st_mtime

    # GPU / MPI / OpenMP metadata
    # Note: Kokkos reports "will use up to N GPU(s) per node" (e.g. 4 on a 4-GPU node),
    # so total GPUs across multi-node runs equals total MPI tasks (1 MPI rank per GPU).
    gpu_m = re.search(r"will use up to (\d+) GPU\(s\)(?:\s+per node)?", text)
    omp_m = re.search(r"using (\d+) OpenMP thread\(s\) per MPI task", text)
    mpi_matches = re.findall(
        r"with (\d+) MPI tasks x (\d+) OpenMP threads", text
    )
    grid_matches = re.findall(r"(\d+) by (\d+) by (\d+) MPI processor grid", text)
    grid_ranks = (
        int(grid_matches[-1][0]) * int(grid_matches[-1][1]) * int(grid_matches[-1][2])
        if grid_matches
        else 0
    )

    # Fallback from filename .G-<N>-t<T> (encodes total GPUs = nodes * gpus_per_node)
    fn_g = re.search(r"\.G-(\d+)-t(\d+)", fname)
    fn_gpus = int(fn_g.group(1)) if fn_g else 0

    parsed_gpus_per_node = int(gpu_m.group(1)) if gpu_m else 0
    mpi_tasks = (
        int(mpi_matches[-1][0])
        if mpi_matches
        else (grid_ranks if grid_ranks > 0 else (fn_gpus if fn_gpus > 0 else parsed_gpus_per_node))
    )
    gpus = mpi_tasks if mpi_tasks > 0 else (fn_gpus if fn_gpus > 0 else parsed_gpus_per_node)

    if parsed_gpus_per_node > 0:
        gpus_per_node = parsed_gpus_per_node
    elif gpus > 0:
        gpus_per_node = min(gpus, default_gpus_per_node)
    else:
        gpus_per_node = default_gpus_per_node

    nodes = max(1, math.ceil(gpus / gpus_per_node)) if gpus > 0 else 1

    omp_threads = (
        int(mpi_matches[-1][1])
        if mpi_matches
        else (int(omp_m.group(1)) if omp_m else (int(fn_g.group(2)) if fn_g else 0))
    )

    # Replication & atoms
    rep_m = re.search(
        r"Replication is creating a (\d+)x(\d+)x(\d+) = (\d+) times larger system",
        text,
    )
    if rep_m:
        repx, repy, repz = int(rep_m.group(1)), int(rep_m.group(2)), int(rep_m.group(3))
    else:
        fn_rep = re.search(r"-(\d+)x(\d+)x(\d+)(?:\.|$)", fname)
        if fn_rep:
            repx, repy, repz = int(fn_rep.group(1)), int(fn_rep.group(2)), int(fn_rep.group(3))
        else:
            repx = repy = repz = 1
    rep_label = f"{repx}x{repy}x{repz}"

    # Atoms & MPI processor grid after replication
    post_rep_m = re.search(
        r"Replication is creating.*?\n\s+orthogonal box.*?\n\s+(\d+ by \d+ by \d+) MPI processor grid\n\s+(\d+) atoms",
        text,
    )
    if post_rep_m:
        mpi_grid = post_rep_m.group(1).replace(" by ", "x")
        atoms = int(post_rep_m.group(2))
    else:
        atoms_all = re.findall(r"^\s+(\d+) atoms\s*$", text, re.M)
        atoms = int(atoms_all[-1]) if atoms_all else 0
        grid_all = re.findall(r"(\d+ by \d+ by \d+) MPI processor grid", text)
        mpi_grid = grid_all[-1].replace(" by ", "x") if grid_all else ""

    # Model
    model_m = re.search(r"Loading\s+.*?(?:MACE|PolarMACE).*?model\s+from\s+'([^']+)'", text, re.I)
    if not model_m:
        model_m = re.search(r"^\s*pair_coeff\s+\*\s+\*\s+(\S+\.json)\b", text, re.M)
    model = model_m.group(1) if model_m else "unknown"

    # Errors
    err_lines = re.findall(r"^ERROR.*$", text, re.M)
    error_msg = "; ".join(err_lines)

    # Loop and performance blocks
    loop_matches = re.findall(
        r"Loop time of ([0-9.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms",
        text,
    )
    perf_matches = re.findall(
        r"Performance:\s*([0-9.]+)\s*ns/day,\s*([0-9.]+)\s*hours/ns,\s*"
        r"([0-9.]+)\s*timesteps/s,\s*([0-9.]+)\s*([kMG]?atom-step/s)",
        text,
    )

    # Memory per MPI rank (avg)
    mem_matches = re.findall(
        r"Per MPI rank memory allocation \(min/avg/max\) = [0-9.]+ \| ([0-9.]+) \| [0-9.]+ Mbytes",
        text,
    )
    mem_mb = float(mem_matches[-1]) if mem_matches else None

    # Timing breakdown blocks
    breakdown_blocks = re.findall(
        r"MPI task timing breakdown:\n"
        r"Section[^\n]+\n-+\n"
        r"((?:[A-Za-z]+\s*\|[^\n]+\n)+)",
        text,
    )

    # Wall time
    wall_m = re.search(r"Total wall time:\s*(\S+)", text)
    wall_time = wall_m.group(1) if wall_m else ""

    # Determine status and which run phase to use (production preferred over equilibration)
    eq_steps: Optional[int] = None
    prod_steps: Optional[int] = None
    if len(loop_matches) >= 2:
        eq_steps = int(loop_matches[0][2])
        prod_steps = int(loop_matches[-1][2])
        status = "completed"
        used_phase = "prod"
    elif len(loop_matches) == 1:
        eq_steps = int(loop_matches[0][2])
        if _is_oom_error(error_msg):
            status = "oom"
        elif err_lines:
            status = "error"
        else:
            status = "eq_only"
        used_phase = "eq"
    else:
        if _is_oom_error(error_msg):
            status = "oom"
        elif err_lines:
            status = "error"
        else:
            status = "incomplete"
        used_phase = "none"

    loop_time_s = ns_per_day = hours_per_ns = timesteps_per_s = None
    katom_step_per_s = katom_step_per_s_per_gpu = None
    if loop_matches and perf_matches:
        loop_time_s = float(loop_matches[-1][0])
        if atoms == 0:
            atoms = int(loop_matches[-1][3])
        p = perf_matches[-1]
        ns_per_day = float(p[0])
        hours_per_ns = float(p[1])
        timesteps_per_s = float(p[2])
        katom_step_per_s = _to_katom_step_s(float(p[3]), p[4])
        if gpus > 0:
            katom_step_per_s_per_gpu = katom_step_per_s / gpus

    timing_pct: dict[str, Optional[float]] = {
        "Pair": None,
        "Neigh": None,
        "Comm": None,
        "Output": None,
        "Modify": None,
        "Other": None,
    }
    if breakdown_blocks:
        last_block = breakdown_blocks[-1]
        for line in last_block.strip().splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) >= 6 and parts[0] in timing_pct:
                try:
                    timing_pct[parts[0]] = float(parts[5])
                except ValueError:
                    pass

    return RunRecord(
        filename=fname,
        status=status,
        error_msg=error_msg,
        model=model,
        gpus=gpus,
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        mpi_tasks=mpi_tasks,
        omp_threads=omp_threads,
        mpi_grid=mpi_grid,
        repx=repx,
        repy=repy,
        repz=repz,
        rep_label=rep_label,
        atoms=atoms,
        atoms_per_gpu=(atoms / gpus) if gpus > 0 else 0.0,
        eq_steps=eq_steps,
        prod_steps=prod_steps,
        used_phase=used_phase,
        loop_time_s=loop_time_s,
        ns_per_day=ns_per_day,
        hours_per_ns=hours_per_ns,
        timesteps_per_s=timesteps_per_s,
        katom_step_per_s=katom_step_per_s,
        katom_step_per_s_per_gpu=katom_step_per_s_per_gpu,
        pair_pct=timing_pct["Pair"],
        neigh_pct=timing_pct["Neigh"],
        comm_pct=timing_pct["Comm"],
        output_pct=timing_pct["Output"],
        modify_pct=timing_pct["Modify"],
        other_pct=timing_pct["Other"],
        mem_mb_per_rank=mem_mb,
        wall_time=wall_time,
        mtime=mtime,
    )


def deduplicate_records(records: list[RunRecord]) -> list[RunRecord]:
    """If multiple logs represent the exact same (rep_label, gpus, omp_threads),
    prefer completed > eq_only > oom/error > incomplete, then most recently modified."""
    rank_order = {"completed": 3, "eq_only": 2, "oom": 1, "error": 1, "incomplete": 0}
    best: dict[tuple, RunRecord] = {}
    for r in records:
        key = (r.rep_label, r.gpus, r.omp_threads)
        if key not in best:
            best[key] = r
        else:
            prev = best[key]
            if (rank_order.get(r.status, 0), r.mtime) > (
                rank_order.get(prev.status, 0),
                prev.mtime,
            ):
                best[key] = r
    return sorted(best.values(), key=lambda x: (x.atoms, x.rep_label, x.gpus))


def write_csv(records: list[RunRecord], out_path: Path) -> None:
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


def fmt_opt(val: Optional[float], fmt: str = ".3f") -> str:
    return f"{val:{fmt}}" if val is not None else "—"


def build_strong_scaling(completed: list[RunRecord]) -> list[dict]:
    """Compute strong-scaling speedup and parallel efficiency relative to the
    smallest GPU count available for each system size (preferring G=1)."""
    by_sys: dict[tuple[int, str], list[RunRecord]] = defaultdict(list)
    for r in completed:
        by_sys[(r.atoms, r.rep_label)].append(r)

    rows = []
    for (atoms, rep_label), group in sorted(by_sys.items()):
        group = sorted(group, key=lambda x: x.gpus)
        if len(group) < 2:
            continue
        base = group[0]
        if base.katom_step_per_s is None or base.katom_step_per_s <= 0:
            continue
        for r in group:
            assert r.katom_step_per_s is not None
            speedup = r.katom_step_per_s / base.katom_step_per_s
            ideal_ratio = r.gpus / base.gpus
            efficiency = (speedup / ideal_ratio) * 100.0
            rows.append(
                {
                    "rep_label": rep_label,
                    "atoms": atoms,
                    "base_gpus": base.gpus,
                    "gpus": r.gpus,
                    "ns_per_day": r.ns_per_day,
                    "katom_step_per_s": r.katom_step_per_s,
                    "speedup": speedup,
                    "ideal_speedup": ideal_ratio,
                    "efficiency_pct": efficiency,
                    "pair_pct": r.pair_pct,
                    "comm_pct": r.comm_pct,
                }
            )
    return rows


def build_weak_scaling(completed: list[RunRecord]) -> dict[int, list[dict]]:
    """Group completed runs with identical integer atoms/GPU across >= 2 GPU counts."""
    by_apg: dict[int, list[RunRecord]] = defaultdict(list)
    for r in completed:
        if r.gpus > 0 and r.atoms % r.gpus == 0:
            by_apg[r.atoms // r.gpus].append(r)

    series: dict[int, list[dict]] = {}
    for apg, group in sorted(by_apg.items()):
        # Keep one per GPU count (prefer highest-z / standard replication if tie)
        by_gpu: dict[int, RunRecord] = {}
        for r in sorted(group, key=lambda x: (x.gpus, x.rep_label)):
            by_gpu[r.gpus] = r
        if len(by_gpu) < 2:
            continue
        ordered = [by_gpu[g] for g in sorted(by_gpu)]
        base = ordered[0]
        if base.ns_per_day is None or base.ns_per_day <= 0:
            continue
        rows = []
        for r in ordered:
            assert r.ns_per_day is not None and r.katom_step_per_s is not None
            weak_eff = (r.ns_per_day / base.ns_per_day) * 100.0
            rows.append(
                {
                    "atoms_per_gpu": apg,
                    "gpus": r.gpus,
                    "rep_label": r.rep_label,
                    "atoms": r.atoms,
                    "ns_per_day": r.ns_per_day,
                    "katom_step_per_s": r.katom_step_per_s,
                    "katom_step_per_s_per_gpu": r.katom_step_per_s_per_gpu,
                    "weak_eff_pct": weak_eff,
                    "base_gpus": base.gpus,
                    "pair_pct": r.pair_pct,
                    "comm_pct": r.comm_pct,
                }
            )
        series[apg] = rows
    return series


def _format_gpu_label(gpus: int, gpus_per_node: int = DEFAULT_GPUS_PER_NODE) -> str:
    """Human-readable GPU + node label, e.g. '4 GPUs (1 node)', '8 GPUs (2 nodes)'."""
    unit = "GPU" if gpus == 1 else "GPUs"
    if gpus_per_node > 0 and gpus >= gpus_per_node:
        nodes = math.ceil(gpus / gpus_per_node)
        n_unit = "node" if nodes == 1 else "nodes"
        return f"{gpus} {unit} ({nodes} {n_unit})"
    return f"{gpus} {unit}"


def _format_gpu_short(gpus: int, gpus_per_node: int = DEFAULT_GPUS_PER_NODE) -> str:
    """Compact GPU + node label for table headers, e.g. '4G (1N)', '8G (2N)'."""
    if gpus_per_node > 0 and gpus >= gpus_per_node:
        nodes = math.ceil(gpus / gpus_per_node)
        return f"{gpus}G ({nodes}N)"
    return f"{gpus}G"


def _format_gpu_tick(gpus: int, gpus_per_node: int = DEFAULT_GPUS_PER_NODE) -> str:
    """Compact two-line x-axis tick label showing GPUs and node count."""
    if gpus_per_node > 0 and gpus >= gpus_per_node:
        nodes = math.ceil(gpus / gpus_per_node)
        return f"{gpus}\n({nodes}N)"
    return str(gpus)


def _format_single_gpu_summary(
    completed: list[RunRecord],
    oom_runs: list[RunRecord],
) -> Optional[str]:
    g1_completed = [r for r in completed if r.gpus == 1]
    if not g1_completed:
        return None
    g1_runs = [r for r in g1_completed if r.atoms >= 10000 and r.katom_step_per_s]
    g1_sat = (
        sum(r.katom_step_per_s for r in g1_runs if r.katom_step_per_s) / len(g1_runs)
        if g1_runs
        else None
    )
    g1_max = max(g1_completed, key=lambda r: r.atoms)
    g1_oom_min = min((r.atoms for r in oom_runs if r.gpus == 1), default=None)

    parts: list[str] = []
    if g1_sat is not None:
        parts.append(f"~**{g1_sat:.1f} katom-step/s** saturation for systems >= 12k atoms")
    max_txt = f"max completed **{g1_max.atoms:,} atoms** (`{g1_max.rep_label}`, {g1_max.ns_per_day:.3f} ns/day)"
    if g1_oom_min is not None:
        parts.append(f"{max_txt} before GPU OOM at {g1_oom_min:,} atoms")
    else:
        parts.append(max_txt)
    return f"- **Single-GPU summary:** {'; '.join(parts)}."


def write_markdown_summary(
    records: list[RunRecord],
    strong_rows: list[dict],
    weak_series: dict[int, list[dict]],
    out_path: Path,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
) -> None:
    completed = [r for r in records if r.status == "completed"]
    non_completed = [r for r in records if r.status != "completed"]
    oom_runs = [r for r in records if r.status == "oom"]
    gpu_counts = sorted({r.gpus for r in completed})

    lines: list[str] = []
    lines.append("# LAMMPS-Kokkos Symmetrix MACE Water Benchmark Summary\n")
    lines.append(
        f"- **Total logs parsed:** {len(records)} "
        f"({len(completed)} completed production runs, {len(non_completed)} partial/failed)"
    )
    lines.append(
        f"- **Node topology:** {gpus_per_node} GPUs per node "
        f"(GPU counts: {', '.join(_format_gpu_short(g, gpus_per_node) for g in gpu_counts)})"
    )
    if completed:
        lines.append(
            f"- **System size range (completed):** {min(r.atoms for r in completed):,} "
            f"to {max(r.atoms for r in completed):,} atoms"
        )
        best = max(completed, key=lambda r: r.katom_step_per_s or 0.0)
        lines.append(
            f"- **Peak aggregate throughput:** {best.katom_step_per_s:.1f} katom-step/s "
            f"({best.rep_label}, {best.atoms:,} atoms on {_format_gpu_label(best.gpus, gpus_per_node)}, {best.ns_per_day:.3f} ns/day)"
        )
    g1_line = _format_single_gpu_summary(completed, oom_runs)
    if g1_line is not None:
        lines.append(g1_line)
    lines.append("")

    # Table 1: Pivot table of ns/day by System x GPUs
    lines.append("## 1. Performance Summary by System Size and GPU Count (Production Runs)\n")
    hdr = (
        "| System | Atoms | "
        + " | ".join(f"{_format_gpu_short(g, gpus_per_node)} (ns/day)" for g in gpu_counts)
        + " |"
    )
    sep = "|---|---:|" + "---:|" * len(gpu_counts)
    lines.append(hdr)
    lines.append(sep)

    by_sys: dict[tuple[int, str], dict[int, RunRecord]] = defaultdict(dict)
    for r in records:
        by_sys[(r.atoms, r.rep_label)][r.gpus] = r

    for (atoms, rep_label), gmap in sorted(by_sys.items()):
        ns_cells = []
        for g in gpu_counts:
            r = gmap.get(g)
            if r is None:
                ns_cells.append("—")
            elif r.status == "completed":
                ns_cells.append(f"{r.ns_per_day:.3f}")
            elif r.status == "eq_only":
                ns_cells.append(f"*{r.ns_per_day:.3f}* (eq)")
            elif r.status == "oom":
                ns_cells.append("OOM")
            else:
                ns_cells.append(r.status)
        lines.append(
            f"| {rep_label} | {atoms:,} | "
            + " | ".join(ns_cells)
            + " |"
        )
    lines.append("")

    # Table 2: Strong Scaling
    lines.append("## 2. Strong Scaling (Speedup & Parallel Efficiency)\n")
    lines.append(
        "| System | Atoms | Baseline GPUs | GPUs | ns/day | Speedup | Ideal | Efficiency (%) | Pair (%) | Comm (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in strong_rows:
        lines.append(
            f"| {row['rep_label']} | {row['atoms']:,} | {row['base_gpus']} | {row['gpus']} | "
            f"{row['ns_per_day']:.3f} | "
            f"{row['speedup']:.2f}× | {row['ideal_speedup']:.2f}× | "
            f"{row['efficiency_pct']:.1f}% | {fmt_opt(row['pair_pct'], '.1f')} | {fmt_opt(row['comm_pct'], '.1f')} |"
        )
    lines.append("")

    # Table 3: Weak Scaling
    if weak_series:
        lines.append("## 3. Weak Scaling (Constant Atoms per GPU)\n")
        lines.append(
            "| Atoms/GPU | GPUs | System | Total Atoms | ns/day | Weak Efficiency (%) | Pair (%) | Comm (%) |"
        )
        lines.append("|---:|---:|---|---:|---:|---:|---:|---:|")
        for apg, rows in sorted(weak_series.items()):
            for row in rows:
                lines.append(
                    f"| {apg:,} | {row['gpus']} | {row['rep_label']} | {row['atoms']:,} | "
                    f"{row['ns_per_day']:.3f} | "
                    f"{row['weak_eff_pct']:.1f}% | "
                    f"{fmt_opt(row['pair_pct'], '.1f')} | {fmt_opt(row['comm_pct'], '.1f')} |"
                )
        lines.append("")

    # Table 4: Partial / Failed Runs
    if non_completed:
        lines.append("## 4. Partial / Failed Runs\n")
        lines.append("| File | System | Atoms | GPUs | Status | Notes |")
        lines.append("|---|---|---:|---:|---|---|")
        for r in non_completed:
            note = (
                r.error_msg
                if r.error_msg
                else f"Equilibration only ({r.eq_steps} steps, {fmt_opt(r.ns_per_day)} ns/day)"
            )
            lines.append(
                f"| `{r.filename}` | {r.rep_label} | {r.atoms:,} | {r.gpus} | {r.status} | {note} |"
            )
        lines.append("")

    # Table 5: Full Detailed Run Table
    lines.append("## 5. Complete Per-Log Timing & Memory Breakdown\n")
    lines.append(
        "| File | System | Atoms | GPUs | Nodes | Grid | Status | Loop (s) | ns/day | Pair % | Comm % | Mem/Rank (MB) | Wall |"
    )
    lines.append("|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|")
    for r in records:
        lines.append(
            f"| `{r.filename}` | {r.rep_label} | {r.atoms:,} | {r.gpus} | {r.nodes} | {r.mpi_grid} | {r.status} | "
            f"{fmt_opt(r.loop_time_s, '.2f')} | {fmt_opt(r.ns_per_day, '.3f')} | "
            f"{fmt_opt(r.pair_pct, '.1f')} | "
            f"{fmt_opt(r.comm_pct, '.1f')} | {fmt_opt(r.mem_mb_per_rank, '.1f')} | {r.wall_time or '—'} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines))


def write_quarto_typst(
    records: list[RunRecord],
    strong_rows: list[dict],
    weak_series: dict[int, list[dict]],
    plot_paths: list[Path],
    out_path: Path,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
) -> None:
    """Write a Quarto (.qmd) document configured for Typst PDF output,
    including auto-computed highlights, embedded plots, and formatted tables."""
    completed = [r for r in records if r.status == "completed"]
    non_completed = [r for r in records if r.status != "completed"]
    oom_runs = [r for r in records if r.status == "oom"]
    gpu_counts = sorted({r.gpus for r in completed})

    # Compute dynamic highlights
    models = sorted({r.model for r in completed if r.model != "unknown"})
    threads = sorted({r.omp_threads for r in completed if r.omp_threads > 0})
    best = max(completed, key=lambda r: r.katom_step_per_s or 0.0) if completed else None
    g1_line = _format_single_gpu_summary(completed, oom_runs)

    lines: list[str] = [
        "---",
        'title: "Symmetrix MACE Water Benchmark"',
        'subtitle: "LAMMPS-Kokkos Multi-GPU Scalability Summary"',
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
        "## Overview & Key Findings",
        "",
        f"- **Logs parsed:** {len(records)} unique configurations "
        f"({len(completed)} completed production runs, {len(non_completed)} partial/failed).",
        f"- **Model(s):** {', '.join(f'`{m}`' for m in models) if models else 'unknown'} "
        f"({', '.join(str(t) for t in threads)} OpenMP threads per GPU, 1 MPI rank per GPU, {gpus_per_node} GPUs/node).",
        f"- **GPU counts tested:** {', '.join(_format_gpu_short(g, gpus_per_node) for g in gpu_counts)}.",
    ]
    if completed:
        lines.append(
            f"- **System size range (completed):** {min(r.atoms for r in completed):,} "
            f"to {max(r.atoms for r in completed):,} atoms."
        )
    if best is not None and best.katom_step_per_s is not None:
        lines.append(
            f"- **Peak aggregate throughput:** **{best.katom_step_per_s:.1f} katom-step/s** "
            f"({best.ns_per_day:.3f} ns/day) for `{best.rep_label}` ({best.atoms:,} atoms) on **{_format_gpu_label(best.gpus, gpus_per_node)}**."
        )
    if g1_line is not None:
        lines.append(g1_line)
    lines.append("")

    # Figures section
    lines.append("## Scalability Graphs")
    lines.append("")

    plot_meta = {
        "01_speed_vs_atoms.png": (
            "fig-size-scaling",
            "Simulation speed (ns/day) versus system size for each GPU count. Hollow markers indicate equilibration-only runs; dotted vertical line marks the 1-GPU OOM threshold.",
        ),
        "02_strong_scaling.png": (
            "fig-strong-scaling",
            "Strong-scaling speedup and parallel efficiency versus GPU count (node counts in parentheses at 4 GPUs/node). Line color encodes system size (atoms); solid lines are relative to 1 GPU and dash-dot lines are relative to the smallest multi-GPU baseline.",
        ),
        "03_weak_scaling.png": (
            "fig-weak-scaling",
            "Weak-scaling efficiency at constant atoms per GPU versus GPU count (node counts in parentheses at 4 GPUs/node). Line color encodes atoms per GPU.",
        ),
    }

    for p in plot_paths:
        rel = os.path.relpath(p, out_path.parent)
        fig_id, caption = plot_meta.get(p.name, (f"fig-{p.stem}", p.stem.replace("_", " ").title()))
        lines.append(f"![{caption}]({rel}){{#{fig_id} width=100%}}")
        lines.append("")

    # Tables section
    lines.append("```{=typst}")
    lines.append("#pagebreak()")
    lines.append("```")
    lines.append("")
    lines.append("## Performance Summary by System Size and GPU Count")
    lines.append("")

    hdr = (
        "| System | Atoms | "
        + " | ".join(f"{_format_gpu_short(g, gpus_per_node)} (ns/d)" for g in gpu_counts)
        + " |"
    )
    sep = "|---|---:|" + "---:|" * len(gpu_counts)
    lines.append(hdr)
    lines.append(sep)

    by_sys: dict[tuple[int, str], dict[int, RunRecord]] = defaultdict(dict)
    for r in records:
        by_sys[(r.atoms, r.rep_label)][r.gpus] = r

    for (atoms, rep_label), gmap in sorted(by_sys.items()):
        ns_cells = []
        for g in gpu_counts:
            r = gmap.get(g)
            if r is None:
                ns_cells.append("—")
            elif r.status == "completed":
                ns_cells.append(f"{r.ns_per_day:.3f}")
            elif r.status == "eq_only":
                ns_cells.append(f"*{r.ns_per_day:.3f}* (eq)")
            elif r.status == "oom":
                ns_cells.append("OOM")
            else:
                ns_cells.append(r.status)
        lines.append(
            f"| {rep_label} | {atoms:,} | "
            + " | ".join(ns_cells)
            + " |"
        )
    lines.append("")

    # Strong Scaling Table
    lines.append("## Strong Scaling (Speedup & Parallel Efficiency)")
    lines.append("")
    lines.append(
        "| System | Atoms | Base | GPUs | ns/day | Speedup | Ideal | Eff. (%) | Pair % | Comm % |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in strong_rows:
        lines.append(
            f"| {row['rep_label']} | {row['atoms']:,} | {row['base_gpus']}G | {row['gpus']}G | "
            f"{row['ns_per_day']:.3f} | "
            f"{row['speedup']:.2f}× | {row['ideal_speedup']:.2f}× | "
            f"{row['efficiency_pct']:.1f}% | {fmt_opt(row['pair_pct'], '.1f')} | {fmt_opt(row['comm_pct'], '.1f')} |"
        )
    lines.append("")

    # Weak Scaling Table
    if weak_series:
        lines.append("## Weak Scaling (Constant Atoms per GPU)")
        lines.append("")
        lines.append(
            "| Atoms/GPU | GPUs | System | Total Atoms | ns/day | Weak Eff. (%) | Pair % | Comm % |"
        )
        lines.append("|---:|---:|---|---:|---:|---:|---:|---:|")
        for apg, rows in sorted(weak_series.items()):
            for row in rows:
                lines.append(
                    f"| {apg:,} | {row['gpus']}G | {row['rep_label']} | {row['atoms']:,} | "
                    f"{row['ns_per_day']:.3f} | "
                    f"{row['weak_eff_pct']:.1f}% | "
                    f"{fmt_opt(row['pair_pct'], '.1f')} | {fmt_opt(row['comm_pct'], '.1f')} |"
                )
        lines.append("")

    # Partial / Failed Runs
    if non_completed:
        lines.append("## Partial & Failed Runs")
        lines.append("")
        lines.append("| File | System | Atoms | GPUs | Status | Notes |")
        lines.append("|---|---|---:|---:|---|---|")
        for r in non_completed:
            if r.error_msg:
                note = re.sub(r"\s*\(src/[^)]+\)", "", r.error_msg)
            else:
                note = f"Equilibration only ({r.eq_steps} steps, {fmt_opt(r.ns_per_day)} ns/day)"
            lines.append(
                f"| `{r.filename}` | {r.rep_label} | {r.atoms:,} | {r.gpus} | {r.status} | {note} |"
            )
        lines.append("")

    # Complete Per-Log Table
    lines.append("## Complete Per-Log Timing & Memory Breakdown")
    lines.append("")
    lines.append(
        "| System | Atoms | GPUs | Nodes | Grid | Status | Loop (s) | ns/day | Pair % | Comm % | Mem (MB) | Wall |"
    )
    lines.append("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|")
    status_short = {"completed": "ok", "eq_only": "eq", "oom": "oom", "error": "err"}
    for r in records:
        st = status_short.get(r.status, r.status)
        lines.append(
            f"| {r.rep_label} | {r.atoms:,} | {r.gpus} | {r.nodes} | {r.mpi_grid} | {st} | "
            f"{fmt_opt(r.loop_time_s, '.2f')} | {fmt_opt(r.ns_per_day, '.3f')} | "
            f"{fmt_opt(r.pair_pct, '.1f')} | "
            f"{fmt_opt(r.comm_pct, '.1f')} | {fmt_opt(r.mem_mb_per_rank, '.1f')} | {r.wall_time or '—'} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines))


def _gpu_colors(gpu_counts: list[int]) -> dict[int, str]:
    palette = [
        "#1f77b4",  # blue
        "#ff7f0e",  # orange
        "#2ca02c",  # green
        "#d62728",  # red
        "#9467bd",  # purple
        "#8c564b",  # brown
        "#e377c2",  # pink
        "#17becf",  # cyan
    ]
    return {g: palette[i % len(palette)] for i, g in enumerate(gpu_counts)}


def _fmt_atoms_short(val: float, _pos: object = None) -> str:
    if val >= 1_000_000:
        v = val / 1_000_000.0
        return f"{v:.0f}M" if abs(v - round(v)) < 1e-6 else f"{v:.1f}M"
    if val >= 1_000:
        v = val / 1_000.0
        return f"{v:.0f}k" if abs(v - round(v)) < 1e-6 else f"{v:.1f}k"
    return f"{val:.0f}"


def _configure_gpu_xaxis(
    ax: plt.Axes,
    gpu_counts: list[int],
    gpus_per_node: int,
) -> None:
    max_g = max(gpu_counts) if gpu_counts else gpus_per_node
    if max_g > gpus_per_node:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.axvline(gpus_per_node, color="gray", ls=":", lw=1.2, alpha=0.65, zorder=1)
    ax.set_xticks(gpu_counts)
    ax.set_xticklabels([_format_gpu_tick(g, gpus_per_node) for g in gpu_counts])
    ax.set_xlabel(f"Number of GPUs ({gpus_per_node} GPUs / node)")


def make_plots(
    records: list[RunRecord],
    strong_rows: list[dict],
    weak_series: dict[int, list[dict]],
    plots_dir: Path,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    completed = [r for r in records if r.status == "completed"]
    eq_only = [r for r in records if r.status == "eq_only"]
    oom_runs = [r for r in records if r.status == "oom"]
    gpu_counts = sorted({r.gpus for r in completed})
    colors = _gpu_colors(gpu_counts)
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    gpu_markers = {g: markers[i % len(markers)] for i, g in enumerate(gpu_counts)}
    max_g = max(gpu_counts) if gpu_counts else gpus_per_node
    has_multinode = max_g > gpus_per_node

    saved: list[Path] = []

    # ------------------------------------------------------------------
    # Plot 1: Simulation Speed (ns/day) vs System Size (Atoms)
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(8.4, 5.2))
    for g in gpu_counts:
        sub = sorted([r for r in completed if r.gpus == g], key=lambda x: x.atoms)
        xs = [r.atoms for r in sub]
        ys_ns = [r.ns_per_day for r in sub]
        ax1.plot(
            xs,
            ys_ns,
            marker=gpu_markers[g],
            color=colors[g],
            lw=2,
            ms=6,
            label=_format_gpu_label(g, gpus_per_node),
        )

    # Mark eq-only runs with hollow markers
    for r in eq_only:
        if r.ns_per_day is not None:
            c = colors.get(r.gpus, "gray")
            ax1.scatter(
                [r.atoms],
                [r.ns_per_day],
                facecolors="none",
                edgecolors=c,
                marker=gpu_markers.get(r.gpus, "o"),
                s=75,
                lw=1.8,
                zorder=5,
                label=f"{_format_gpu_short(r.gpus, gpus_per_node)} (eq-only: {r.rep_label})",
            )

    # Annotate OOM boundary for 1 GPU (or any GPU count with OOM)
    for g in sorted({r.gpus for r in oom_runs}):
        min_oom_atoms = min(r.atoms for r in oom_runs if r.gpus == g)
        ax1.axvline(
            min_oom_atoms,
            color=colors.get(g, "red"),
            ls=":",
            alpha=0.65,
            lw=1.4,
            label=f"{_format_gpu_short(g, gpus_per_node)} OOM ({min_oom_atoms:,} atoms)",
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of Atoms")
    ax1.set_ylabel("Simulation Speed (ns / day)")
    ax1.set_title("Symmetrix MACE Foundation (Water, 8 OMP threads/GPU) — Simulation Speed vs. System Size")
    ax1.legend(loc="best", framealpha=0.9)

    fig.tight_layout()
    p1 = plots_dir / "01_speed_vs_atoms.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Plot 2: Strong Scaling (Speedup & Parallel Efficiency vs GPUs)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=False)
    by_sys: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in strong_rows:
        by_sys[(row["atoms"], row["rep_label"])].append(row)

    cmap = plt.get_cmap("viridis")
    sys_keys = sorted(by_sys.keys())
    atoms_vals = [k[0] for k in sys_keys] or [1, 10]
    norm = mcolors.LogNorm(vmin=min(atoms_vals), vmax=max(max(atoms_vals), min(atoms_vals) * 1.1))

    # Ideal lines
    g_line = np.geomspace(1, max_g, 100) if has_multinode else np.linspace(1, max_g, 100)
    ax1.plot(g_line, g_line, "k--", lw=1.5, alpha=0.75)
    ax2.axhline(100.0, color="k", ls="--", lw=1.5, alpha=0.75)

    has_base_1 = False
    has_base_multi = False
    for atoms, rep_label in sys_keys:
        rows = sorted(by_sys[(atoms, rep_label)], key=lambda x: x["gpus"])
        base_g = rows[0]["base_gpus"]
        col = cmap(norm(atoms))
        xs = [r["gpus"] for r in rows]
        if base_g == 1:
            has_base_1 = True
            ys_sp = [r["speedup"] for r in rows]
            ys_eff = [r["efficiency_pct"] for r in rows]
            ls = "-"
        else:
            has_base_multi = True
            # Anchor at ideal speedup = base_g so slope can be compared visually
            ys_sp = [r["speedup"] * base_g for r in rows]
            ys_eff = [r["efficiency_pct"] for r in rows]
            ls = "-."
        ax1.plot(xs, ys_sp, marker="o", ls=ls, color=col, lw=1.8, ms=5, alpha=0.9)
        ax2.plot(xs, ys_eff, marker="o", ls=ls, color=col, lw=1.8, ms=5, alpha=0.9)

    _configure_gpu_xaxis(ax1, gpu_counts, gpus_per_node)
    if has_multinode:
        ax1.set_yscale("log", base=2)
        sp_ticks = [2**k for k in range(0, int(math.ceil(math.log2(max_g))) + 1)]
        ax1.set_yticks(sp_ticks)
        ax1.set_yticklabels([str(t) for t in sp_ticks])
        ax1.yaxis.set_minor_locator(mticker.NullLocator())
        ax1.set_ylim(bottom=0.5)
    else:
        ax1.set_ylim(bottom=0)
    ax1.set_ylabel("Speedup (anchored at baseline GPUs)")
    ax1.set_title("Strong Scaling — Speedup")

    _configure_gpu_xaxis(ax2, gpu_counts, gpus_per_node)
    ax2.set_ylabel("Parallel Efficiency (%)")
    ax2.set_title("Strong Scaling — Parallel Efficiency")
    ax2.set_ylim(0, 115)

    # Compact style-only legend placed cleanly above both subplots (no clutter inside plots)
    style_handles = [
        mlines.Line2D([], [], color="k", ls="--", lw=1.5, label="Ideal scaling"),
    ]
    if has_base_1:
        style_handles.append(
            mlines.Line2D([], [], color="#444444", ls="-", marker="o", ms=5, lw=1.8, label="Baseline: 1 GPU")
        )
    if has_base_multi:
        style_handles.append(
            mlines.Line2D([], [], color="#444444", ls="-.", marker="o", ms=5, lw=1.8, label="Baseline: >1 GPU")
        )
    if has_multinode:
        style_handles.append(
            mlines.Line2D([], [], color="gray", ls=":", lw=1.4, label=f"1-node boundary ({gpus_per_node} GPUs)")
        )

    fig.suptitle(
        "Symmetrix MACE Foundation (Water) — Strong Scaling",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        handles=style_handles,
        loc="upper center",
        bbox_to_anchor=(0.46, 0.935),
        ncol=len(style_handles),
        frameon=True,
        framealpha=0.95,
        fontsize=9,
    )
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.06, right=0.88, wspace=0.22)
    cbar_ax = fig.add_axes([0.90, 0.14, 0.018, 0.67])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("System Size (atoms)", fontsize=10)
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_atoms_short))

    p2 = plots_dir / "02_strong_scaling.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Plot 3: Weak Scaling (Constant Atoms per GPU)
    # ------------------------------------------------------------------
    fig, ax2 = plt.subplots(figsize=(9.2, 5.4))
    if weak_series:
        ax2.axhline(100.0, color="k", ls="--", lw=1.4, alpha=0.75)
        apg_vals = sorted(weak_series.keys())
        use_colorbar = len(weak_series) > 6

        if use_colorbar:
            w_cmap = plt.get_cmap("viridis")
            w_norm = mcolors.LogNorm(vmin=min(apg_vals), vmax=max(max(apg_vals), min(apg_vals) * 1.1))
            has_w_base_1 = False
            has_w_base_multi = False
            for apg in apg_vals:
                rows = weak_series[apg]
                xs = [r["gpus"] for r in rows]
                ys = [r["weak_eff_pct"] for r in rows]
                base_g = rows[0]["base_gpus"]
                col = w_cmap(w_norm(apg))
                if base_g == 1:
                    has_w_base_1 = True
                    ls = "-"
                else:
                    has_w_base_multi = True
                    ls = "-."
                ax2.plot(xs, ys, marker="s", ls=ls, lw=2.0, ms=5.5, color=col, alpha=0.9)

            _configure_gpu_xaxis(ax2, gpu_counts, gpus_per_node)
            ax2.set_ylabel("Weak-Scaling Efficiency (%)")
            ax2.set_ylim(0, 118)

            w_handles = [
                mlines.Line2D([], [], color="k", ls="--", lw=1.4, label="Ideal (100%)"),
            ]
            if has_w_base_1:
                w_handles.append(
                    mlines.Line2D([], [], color="#444444", ls="-", marker="s", ms=5.5, lw=2.0, label="Baseline: 1 GPU")
                )
            if has_w_base_multi:
                w_handles.append(
                    mlines.Line2D([], [], color="#444444", ls="-.", marker="s", ms=5.5, lw=2.0, label="Baseline: >1 GPU")
                )
            if has_multinode:
                w_handles.append(
                    mlines.Line2D([], [], color="gray", ls=":", lw=1.4, label=f"1-node boundary ({gpus_per_node} GPUs)")
                )

            ax2.set_title(
                "Symmetrix MACE Foundation (Water) — Weak Scaling (Constant Atoms / GPU)",
                pad=30,
            )
            ax2.legend(
                handles=w_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.005),
                ncol=len(w_handles),
                frameon=True,
                framealpha=0.95,
                fontsize=8.8,
            )
            sm_w = plt.cm.ScalarMappable(cmap=w_cmap, norm=w_norm)
            sm_w.set_array([])
            cbar_w = fig.colorbar(sm_w, ax=ax2, pad=0.02, aspect=25)
            cbar_w.set_label("Atoms / GPU", fontsize=10)
            cbar_w.ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_atoms_short))
        else:
            w_colors = plt.get_cmap("tab10")
            for idx, (apg, rows) in enumerate(sorted(weak_series.items())):
                xs = [r["gpus"] for r in rows]
                ys = [r["weak_eff_pct"] for r in rows]
                base_g = rows[0]["base_gpus"]
                ax2.plot(
                    xs,
                    ys,
                    marker="s",
                    lw=2.2,
                    ms=6.5,
                    color=w_colors(idx % 10),
                    label=f"{apg:,} atoms/GPU (base {base_g}G)",
                )
                for r in rows:
                    ax2.annotate(
                        f"{r['rep_label']}\n({r['ns_per_day']:.3f} ns/d)",
                        (r["gpus"], r["weak_eff_pct"]),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=8,
                    )
            _configure_gpu_xaxis(ax2, gpu_counts, gpus_per_node)
            ax2.set_ylabel("Weak-Scaling Efficiency (%)")
            ax2.set_title("Symmetrix MACE Foundation (Water) — Weak Scaling (Constant Atoms / GPU)")
            ax2.set_ylim(0, 120)
            ax2.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                framealpha=0.95,
                fontsize=8.5,
            )
    else:
        ax2.text(
            0.5,
            0.5,
            "No weak-scaling series detected yet\n(need >=2 GPU counts at identical atoms/GPU)",
            ha="center",
            va="center",
            transform=ax2.transAxes,
        )
        ax2.set_title("Weak Scaling")

    fig.tight_layout()
    p3 = plots_dir / "03_weak_scaling.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize LAMMPS log-* benchmark files into tables and scalability graphs."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("."),
        help="Directory containing log-* files (default: current directory).",
    )
    parser.add_argument(
        "--pattern",
        default="log-*",
        help="Glob pattern for log files (default: 'log-*').",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Output directory for CSV, Markdown/Quarto summary, and PNG plots (default: benchmark_results).",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=DEFAULT_GPUS_PER_NODE,
        help=f"Number of GPUs per compute node (default: {DEFAULT_GPUS_PER_NODE}).",
    )
    parser.add_argument(
        "--render-pdf",
        action="store_true",
        help="Render the generated Quarto document to PDF via Typst using `quarto render`.",
    )
    args = parser.parse_args()

    log_paths = sorted(Path(p) for p in glob.glob(str(args.dir / args.pattern)))
    if not log_paths:
        raise SystemExit(f"No files matching {args.dir / args.pattern}")

    raw_records = [parse_log(p, default_gpus_per_node=args.gpus_per_node) for p in log_paths]
    records = deduplicate_records(raw_records)
    completed = [r for r in records if r.status == "completed"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "summary.csv"
    md_path = args.out_dir / "summary.md"
    qmd_path = args.out_dir / "summary.qmd"
    plots_dir = args.out_dir / "plots"

    strong_rows = build_strong_scaling(completed)
    weak_series = build_weak_scaling(completed)

    write_csv(records, csv_path)
    write_markdown_summary(records, strong_rows, weak_series, md_path, gpus_per_node=args.gpus_per_node)
    plot_paths = make_plots(records, strong_rows, weak_series, plots_dir, gpus_per_node=args.gpus_per_node)
    write_quarto_typst(records, strong_rows, weak_series, plot_paths, qmd_path, gpus_per_node=args.gpus_per_node)

    print(f"Parsed {len(raw_records)} log files ({len(records)} unique configurations).")
    print(f"  Completed: {len(completed)} | Partial/Failed: {len(records) - len(completed)}")
    print(f"  CSV:      {csv_path}")
    print(f"  Markdown: {md_path}")
    print(f"  Quarto:   {qmd_path}")
    for p in plot_paths:
        print(f"  Plot:     {p}")

    if args.render_pdf:
        quarto_bin = shutil.which("quarto")
        if not quarto_bin:
            raise SystemExit("`quarto` not found on PATH; cannot render PDF.")
        cmd = [quarto_bin, "render", str(qmd_path), "--to", "typst"]
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"  PDF:      {qmd_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
