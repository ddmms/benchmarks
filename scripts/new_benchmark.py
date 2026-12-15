#!/usr/bin/env python3
"""Scaffold a new LAMMPS + Symmetrix benchmark run directory from templates/.

Examples:
    uv run scripts/new_benchmark.py --list
    uv run scripts/new_benchmark.py --machine mary-coombs --system water --model models/mace-mh-1.model --head omol
    uv run scripts/new_benchmark.py --machine mary-coombs --system water --model models/MACE-POLAR-1-M.model
    uv run scripts/new_benchmark.py --machine mary-coombs --system uio66 --model models/MACE-POLAR-1-M.model
    uv run scripts/new_benchmark.py --machine scarf --system diamond --model models/mace-mp-0b3-medium.model --dry-run
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"
MACHINES_DIR = TEMPLATES_DIR / "machines"
SYSTEMS_DIR = TEMPLATES_DIR / "systems"
LMP_TMPL_DIR = TEMPLATES_DIR / "lammps-symmetrix"
MODELS_DIR = REPO_ROOT / "models"


def parse_env_file(path: Path) -> dict[str, str]:
    """Extract simple KEY=VALUE assignments and MASS_BLOCK heredoc from a .env file."""
    text = path.read_text()
    values: dict[str, str] = {}

    heredoc = re.search(r"MASS_BLOCK=\$\(cat <<'EOF'\n(.*?)\nEOF\n\)", text, re.S)
    if heredoc:
        values["MASS_BLOCK"] = heredoc.group(1)

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r'^([A-Z0-9_]+)=(?:"([^"]*)"|\'([^\']*)\'|([^\s#]+))$', stripped)
        if m:
            key = m.group(1)
            val = m.group(2) if m.group(2) is not None else (
                m.group(3) if m.group(3) is not None else m.group(4)
            )
            values[key] = val

    return values


def available_machines() -> list[str]:
    return sorted(
        p.stem for p in MACHINES_DIR.glob("*.env") if p.stem != "template"
    )


def available_systems() -> list[str]:
    return sorted(
        p.name for p in SYSTEMS_DIR.iterdir()
        if p.is_dir() and p.name != "template" and (p / "system.env").is_file()
    )


def available_models() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(MODELS_DIR.glob("*.model"))


def derive_model_tag(model_path: Path, head: str) -> str:
    stem = model_path.stem.lower()
    stem = re.sub(r"^mace-(?:mp-)?", "", stem)
    stem = re.sub(r"-medium$", "", stem)
    if head:
        head_short = head.removeprefix("matpes_").lower()
        return f"{stem}-{head_short}"
    return stem


def is_polar_model(model_path: Path, explicit_polar: bool) -> bool:
    return explicit_polar or ("polar" in model_path.stem.lower())


def polar_supported_systems() -> list[str]:
    supported = []
    for s in available_systems():
        meta = parse_env_file(SYSTEMS_DIR / s / "system.env")
        if meta.get("POLAR_SUPPORTED", "0") == "1":
            supported.append(s)
    return supported


def derive_model_json(model_path: Path, head: str, extract_symbols: str) -> str:
    stem = model_path.stem
    sym_tag = "-".join(extract_symbols.split())
    if head:
        head_short = head.removeprefix("matpes_")
        return f"{stem}-{head_short}-{sym_tag}.json"
    return f"{stem}-{sym_tag}.json"


def render_template(template_path: Path, replacements: dict[str, str]) -> str:
    content = template_path.read_text()
    for key, val in replacements.items():
        content = content.replace(f"{{{{{key}}}}}", val)
    unresolved = re.findall(r"\{\{[A-Z0-9_]+\}\}", content)
    if unresolved:
        raise ValueError(f"Unresolved placeholders in {template_path.name}: {sorted(set(unresolved))}")
    return content


def list_options() -> None:
    print("Machines (templates/machines/):")
    for m in available_machines():
        meta = parse_env_file(MACHINES_DIR / f"{m}.env")
        print(f"  - {m:<14} (gpu={meta.get('GPU_LABEL', '?')}, gpus/node={meta.get('GPUS_PER_NODE', '?')})")

    print("\nSystems (templates/systems/):")
    for s in available_systems():
        meta = parse_env_file(SYSTEMS_DIR / s / "system.env")
        polar_flag = ", polar=yes" if meta.get("POLAR_SUPPORTED", "0") == "1" else ""
        print(
            f"  - {s:<14} (name={meta.get('SYSTEM_NAME', s)}, "
            f"atoms/cell={meta.get('ATOMS_PER_CELL', '?')}, elements={meta.get('ELEMENTS', '?')}{polar_flag})"
        )

    print("\nModels (models/):")
    models = available_models()
    if models:
        for mod in models:
            print(f"  - {mod.relative_to(REPO_ROOT)}")
    else:
        print("  (none found)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scaffold a LAMMPS + Symmetrix benchmark run directory from templates/."
    )
    parser.add_argument("--list", action="store_true", help="List available machines, systems, and models.")
    parser.add_argument("--machine", help="Machine profile name (e.g. mary-coombs, scarf).")
    parser.add_argument("--system", help="System key (e.g. diamond, nacl, water, uio66).")
    parser.add_argument("--model", help="Path to MACE .model file (relative to repo root or absolute).")
    parser.add_argument("--head", default="", help="Optional multi-head name (e.g. omol, matpes_r2scan).")
    parser.add_argument("--model-tag", default="", help="Short tag used in the run directory name.")
    parser.add_argument("--model-json", default="", help="Output Symmetrix JSON filename.")
    parser.add_argument("--out-dir", type=Path, help="Target run directory (defaults to <machine>/runs/run-...).")
    parser.add_argument("--omp-threads", type=int, help="Override default OMP_NUM_THREADS for run.sh.")
    parser.add_argument("--temp", default="100.0", help="Simulation temperature in K (default: 100.0).")
    parser.add_argument("--dt", default="0.001", help="Timestep in ps (default: 0.001).")
    parser.add_argument("--tdamp", default="0.1", help="Thermostat damping in ps (default: 0.1).")
    parser.add_argument("--seed", default="2042", help="Velocity/thermostat RNG seed (default: 2042).")
    parser.add_argument("--thermo-freq", default="100", help="Thermo & dump frequency (default: 100).")
    parser.add_argument("--eq-steps", default="100", help="Equilibration steps (default: 100).")
    parser.add_argument("--prod-steps", default="500", help="Production steps (default: 500).")
    parser.add_argument(
        "--polar",
        action="store_true",
        help="Use symmetrix/mace/polar(/cuda) pair style (auto-enabled if model filename contains 'polar').",
    )
    parser.add_argument("--polar-charge", default=None, help="Total charge Q for MACE-POLAR (default: system.env POLAR_CHARGE or 0).")
    parser.add_argument("--polar-spin", default=None, help="Spin multiplicity S for MACE-POLAR (default: system.env POLAR_SPIN or 1).")
    parser.add_argument("--polar-mesh", default=None, help="SPME mesh spacing h in Angstrom for MACE-POLAR (default: system.env POLAR_MESH or 0.7).")
    parser.add_argument("--polar-order", default=None, help="SPME B-spline order P for MACE-POLAR (default: system.env POLAR_ORDER or 8).")
    parser.add_argument(
        "--polar-grid",
        choices=("lammps", "local"),
        default=None,
        help="GPU FFT grid mode for symmetrix/mace/polar/cuda (default: system.env POLAR_GRID or lammps).",
    )
    parser.add_argument("--polar-float32-mixed", action="store_true", help="Enable float32-mixed precision for symmetrix/mace/polar/cuda.")
    parser.add_argument("--polar-direct", action="store_true", help="Enable direct Ewald sum flag for MACE-POLAR.")
    parser.add_argument("--polar-cpu", action="store_true", help="Use CPU pair style symmetrix/mace/polar instead of symmetrix/mace/polar/cuda.")
    parser.add_argument("--pair-style", default="", help="Override complete LAMMPS pair_style arguments.")
    parser.add_argument(
        "--lmp-dir",
        default="",
        help="Optional default LAMMPS install prefix to embed as an overridable LMP_DIR in run scripts (omitted by default for auto-discovery).",
    )
    parser.add_argument("--include-ase-check", action="store_true", help="Also generate ase-check.py.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files in target directory.")
    parser.add_argument("--dry-run", action="store_true", help="Show planned actions without writing files.")
    args = parser.parse_args()

    if args.list:
        list_options()
        return

    missing = [flag for flag in ("machine", "system", "model") if not getattr(args, flag)]
    if missing:
        parser.error(f"Missing required arguments: {', '.join('--' + m for m in missing)} (or pass --list)")

    machine_env = MACHINES_DIR / f"{args.machine}.env"
    if not machine_env.is_file():
        raise SystemExit(f"Unknown machine '{args.machine}'. Available: {', '.join(available_machines())}")

    system_dir = SYSTEMS_DIR / args.system
    system_env = system_dir / "system.env"
    if args.system == "template" or not system_env.is_file():
        raise SystemExit(f"Unknown system '{args.system}'. Available: {', '.join(available_systems())}")

    machine_meta = parse_env_file(machine_env)
    system_meta = parse_env_file(system_env)

    model_input = Path(args.model)
    if not model_input.is_absolute() and not (REPO_ROOT / model_input).exists() and (MODELS_DIR / model_input).exists():
        model_input = Path("models") / model_input

    polar_mode = is_polar_model(model_input, args.polar)
    if polar_mode and system_meta.get("POLAR_SUPPORTED", "0") != "1":
        supported = ", ".join(polar_supported_systems()) or "none"
        raise SystemExit(
            f"System '{args.system}' is not configured for MACE-POLAR benchmarking. "
            f"Polar-enabled systems: {supported}"
        )

    polar_charge = str(args.polar_charge if args.polar_charge is not None else system_meta.get("POLAR_CHARGE", "0"))
    polar_spin = str(args.polar_spin if args.polar_spin is not None else system_meta.get("POLAR_SPIN", "1"))
    polar_mesh = str(args.polar_mesh if args.polar_mesh is not None else system_meta.get("POLAR_MESH", "0.7"))
    polar_order = str(args.polar_order if args.polar_order is not None else system_meta.get("POLAR_ORDER", "8"))
    polar_grid = str(args.polar_grid if args.polar_grid is not None else system_meta.get("POLAR_GRID", "lammps"))

    if args.pair_style:
        pair_style = args.pair_style
    elif polar_mode:
        style_name = "symmetrix/mace/polar" if args.polar_cpu else "symmetrix/mace/polar/cuda"
        parts = [
            style_name,
            "charge", polar_charge,
            "spin", polar_spin,
            "mesh", polar_mesh,
            "order", polar_order,
        ]
        if args.polar_direct:
            parts.append("direct")
        if not args.polar_cpu:
            parts.extend(["grid", polar_grid])
            if args.polar_float32_mixed:
                parts.append("float32-mixed")
        pair_style = " ".join(parts)
    else:
        pair_style = "symmetrix/mace/foundation"

    if polar_mode:
        ase_device = "cpu" if args.polar_cpu else "cuda"
        ase_import = "from symmetrix.experimental import MACEPolar"
        ase_calc_setup = (
            f'atoms.calc = MACEPolar("{model_json if args.model_json else derive_model_json(model_input, args.head, system_meta["EXTRACT_SYMBOLS"])}", device="{ase_device}")\n'
            f"atoms.info.update(charge={polar_charge}, spin={polar_spin})"
        )
    else:
        ase_import = "from symmetrix.experimental import MACEFoundation"
        ase_calc_setup = (
            f'atoms.calc = MACEFoundation("{model_json if args.model_json else derive_model_json(model_input, args.head, system_meta["EXTRACT_SYMBOLS"])}", device="cuda", dtype="float64")'
        )

    model_tag = args.model_tag or derive_model_tag(model_input, args.head)
    model_json = args.model_json or derive_model_json(model_input, args.head, system_meta["EXTRACT_SYMBOLS"])

    system_name = system_meta["SYSTEM_NAME"]
    gpu_label = machine_meta.get("GPU_LABEL", "gpu")
    out_dir = args.out_dir or (REPO_ROOT / args.machine / "runs" / f"run-{system_name}-{model_tag}-{gpu_label}")
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    repo_root_rel = os.path.relpath(REPO_ROOT, out_dir)
    omp_threads = str(args.omp_threads or machine_meta.get("DEFAULT_OMP_THREADS", "8"))

    lmp_dir_export = f'export LMP_DIR="${{LMP_DIR:-{args.lmp_dir}}}"\n' if args.lmp_dir else ""

    replacements = {
        "MACHINE_NAME": args.machine,
        "GPU_LABEL": gpu_label,
        "SYSTEM_KEY": args.system,
        "SYSTEM_NAME": system_name,
        "ATOMS_PER_CELL": system_meta["ATOMS_PER_CELL"],
        "DATA_FILE": system_meta["DATA_FILE"],
        "ELEMENTS": system_meta["ELEMENTS"],
        "EXTRACT_SYMBOLS": system_meta["EXTRACT_SYMBOLS"],
        "MASS_BLOCK": system_meta["MASS_BLOCK"],
        "MODEL_PATH": str(model_input),
        "MODEL_HEAD": args.head,
        "MODEL_JSON": model_json,
        "PAIR_STYLE": pair_style,
        "ASE_IMPORT": ase_import,
        "ASE_CALC_SETUP": ase_calc_setup,
        "LMP_DIR_EXPORT": lmp_dir_export,
        "OMP_THREADS": omp_threads,
        "REPO_ROOT_REL": repo_root_rel,
        "TEMP": str(args.temp),
        "DT": str(args.dt),
        "TDAMP": str(args.tdamp),
        "SEED": str(args.seed),
        "THERMO_FREQ": str(args.thermo_freq),
        "EQ_STEPS": str(args.eq_steps),
        "PROD_STEPS": str(args.prod_steps),
    }

    files_to_render: list[tuple[Path, str, bool]] = [
        (LMP_TMPL_DIR / "in.lammps.tmpl", f"in.{system_name}", False),
        (LMP_TMPL_DIR / "run.sh.tmpl", "run.sh", True),
        (LMP_TMPL_DIR / "run-max.sh.tmpl", "run-max.sh", True),
        (LMP_TMPL_DIR / "convert.sh.tmpl", "convert.sh", True),
    ]
    if args.include_ase_check:
        files_to_render.append((LMP_TMPL_DIR / "ase-check.py.tmpl", "ase-check.py", False))

    data_src = system_dir / system_meta["DATA_FILE"]
    data_dst = out_dir / system_meta["DATA_FILE"]

    if args.dry_run:
        print(f"[dry-run] Target directory: {out_dir}")
        print(f"[dry-run] Copy:   {data_src.relative_to(REPO_ROOT)} -> {data_dst}")
        for tmpl, out_name, executable in files_to_render:
            mode = " (+x)" if executable else ""
            print(f"[dry-run] Render: {tmpl.relative_to(REPO_ROOT)} -> {out_dir / out_name}{mode}")
        return

    if out_dir.exists() and not args.force:
        raise SystemExit(f"Target directory already exists: {out_dir} (pass --force to overwrite)")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_src, data_dst)

    for tmpl, out_name, executable in files_to_render:
        dst = out_dir / out_name
        dst.write_text(render_template(tmpl, replacements))
        if executable:
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"Created benchmark directory: {out_dir}")
    print("Next steps:")
    print(f"  cd {out_dir}")
    print("  ./convert.sh        # extract Symmetrix JSON from MACE .model")
    print("  ./run.sh 1 1        # run 1-GPU sweep (args: <gpus_per_node> <nodes>)")


if __name__ == "__main__":
    main()
