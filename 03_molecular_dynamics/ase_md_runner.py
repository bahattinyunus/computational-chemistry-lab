"""ASE Langevin NVT molecular dynamics runner supporting EMT, MACE, or xTB calculators."""

from __future__ import annotations

import argparse
from pathlib import Path


def _build_calculator(name: str):
    key = name.lower()
    if key == "emt":
        from ase.calculators.emt import EMT
        return EMT()
    if key == "mace":
        try:
            from mace.calculators import mace_mp
        except ImportError as exc:
            raise ImportError("mace-torch is required for --calculator mace.") from exc
        return mace_mp(model="medium", default_dtype="float32")
    if key == "xtb":
        try:
            from xtb.ase.calculator import XTB
        except ImportError as exc:
            raise ImportError("xtb-python is required for --calculator xtb.") from exc
        return XTB(method="GFN2-xTB")
    raise ValueError(f"Unsupported calculator '{name}'. Choose emt, mace, or xtb.")


def run_ase_md(
    xyz_path: str | Path,
    calculator: str = "emt",
    temperature_k: float = 300.0,
    steps: int = 1000,
    timestep_fs: float = 1.0,
    traj_path: str | Path = "ase_md.traj",
) -> None:
    """Run NVT Langevin MD in ASE on an input XYZ structure."""
    try:
        from ase import units
        from ase.io import read
        from ase.md.langevin import Langevin
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    except ImportError as exc:
        raise ImportError("ASE is required (`pip install ase`).") from exc

    atoms = read(str(xyz_path))
    atoms.calc = _build_calculator(calculator)

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k)
    dyn = Langevin(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature_k,
        friction=0.01 / units.fs,
        trajectory=str(traj_path),
    )

    def _log_status() -> None:
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        temp = ekin / (1.5 * units.kB * len(atoms))
        print(f"Step {dyn.nsteps:6d} | Epot: {epot:10.4f} eV | T: {temp:7.2f} K")

    dyn.attach(_log_status, interval=max(1, steps // 10))
    dyn.run(steps)
    print(f"Saved ASE trajectory to {traj_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ASE Langevin MD simulation.")
    parser.add_argument("--xyz", type=Path, required=True, help="Input XYZ file.")
    parser.add_argument(
        "--calculator",
        choices=["emt", "mace", "xtb"],
        default="emt",
        help="ASE energy/force calculator backend.",
    )
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in Kelvin.")
    parser.add_argument("--steps", type=int, default=1000, help="Number of MD steps.")
    parser.add_argument("--timestep-fs", type=float, default=1.0, help="Timestep in femtoseconds.")
    parser.add_argument("--traj", type=Path, default=Path("ase_md.traj"), help="Output ASE trajectory.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_ase_md(
        xyz_path=args.xyz,
        calculator=args.calculator,
        temperature_k=args.temperature,
        steps=args.steps,
        timestep_fs=args.timestep_fs,
        traj_path=args.traj,
    )


if __name__ == "__main__":
    main()
