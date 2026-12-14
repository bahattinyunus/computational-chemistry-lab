"""Equivariant ML potential evaluation and geometry optimization via MACE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import ev_to_hartree


def evaluate_mace(
    xyz_path: str | Path,
    model_family: str = "mace-mp",
    model_size: str = "medium",
    device: str = "auto",
    optimize: bool = False,
    fmax: float = 0.05,
    out_xyz: str | Path | None = None,
) -> dict[str, object]:
    """Evaluate single-point energy/forces (and optional BFGS optimization) with MACE."""
    try:
        from ase.io import read, write
        from ase.optimize import BFGS
    except ImportError as exc:
        raise ImportError("ASE is required (`pip install ase`).") from exc

    try:
        import torch
        from mace.calculators import mace_mp, mace_off
    except ImportError as exc:
        raise ImportError("mace-torch and torch are required (`pip install mace-torch`).") from exc

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    atoms = read(str(xyz_path))

    if model_family == "mace-mp":
        calc = mace_mp(model=model_size, device=resolved_device, default_dtype="float32")
    elif model_family == "mace-off":
        calc = mace_off(model=model_size, device=resolved_device, default_dtype="float32")
    else:
        raise ValueError("model_family must be 'mace-mp' or 'mace-off'.")

    atoms.calc = calc

    if optimize:
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=fmax)
        if out_xyz is not None:
            Path(out_xyz).parent.mkdir(parents=True, exist_ok=True)
            write(str(out_xyz), atoms)

    energy_ev = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))

    return {
        "device": resolved_device,
        "model": f"{model_family}:{model_size}",
        "energy_ev": energy_ev,
        "energy_hartree": ev_to_hartree(energy_ev),
        "max_force_ev_ang": max_force,
        "optimized": optimize,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate MACE energy/forces and optional BFGS opt.")
    parser.add_argument("--xyz", type=Path, required=True, help="Input XYZ file.")
    parser.add_argument("--family", choices=["mace-mp", "mace-off"], default="mace-mp")
    parser.add_argument("--size", default="medium", help="MACE model size (small/medium/large).")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda.")
    parser.add_argument("--optimize", action="store_true", help="Run BFGS geometry optimization.")
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence threshold (eV/A).")
    parser.add_argument("--out", type=Path, help="Output XYZ path if --optimize is enabled.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    res = evaluate_mace(
        xyz_path=args.xyz,
        model_family=args.family,
        model_size=args.size,
        device=args.device,
        optimize=args.optimize,
        fmax=args.fmax,
        out_xyz=args.out,
    )
    print(f"Model           : {res['model']} ({res['device']})")
    print(f"Energy          : {res['energy_hartree']:.6f} Hartree ({res['energy_ev']:.4f} eV)")
    print(f"Max Force       : {res['max_force_ev_ang']:.5f} eV/A")
    if args.optimize and args.out:
        print(f"Saved Optimized : {args.out}")


if __name__ == "__main__":
    main()
