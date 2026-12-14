"""OpenMM GPU/CPU Langevin NVT molecular dynamics runner for PDB systems."""

from __future__ import annotations

import argparse
from pathlib import Path


def run_openmm_nvt(
    pdb_path: str | Path,
    temperature_k: float = 300.0,
    steps: int = 10000,
    timestep_fs: float = 2.0,
    report_interval: int = 500,
    out_dcd: str | Path = "trajectory.dcd",
    out_csv: str | Path = "md_scalars.csv",
) -> None:
    """Run energy minimization and Langevin NVT simulation using OpenMM."""
    try:
        import openmm
        from openmm import app, unit
    except ImportError as exc:
        raise ImportError(
            "OpenMM is required for classical MD simulations. "
            "Install via Conda (`conda install -c conda-forge openmm`)."
        ) from exc

    pdb = app.PDBFile(str(pdb_path))
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    system = forcefield.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
    )

    integrator = openmm.LangevinMiddleIntegrator(
        temperature_k * unit.kelvin,
        1.0 / unit.picosecond,
        timestep_fs * unit.femtoseconds,
    )

    platform = None
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            platform = openmm.Platform.getPlatformByName(name)
            break
        except Exception:
            continue

    simulation = (
        app.Simulation(pdb.topology, system, integrator, platform)
        if platform is not None
        else app.Simulation(pdb.topology, system, integrator)
    )
    simulation.context.setPositions(pdb.positions)

    print(f"Using OpenMM platform: {simulation.context.getPlatform().getName()}")
    print("Minimizing energy...")
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(temperature_k * unit.kelvin)

    simulation.reporters.append(app.DCDReporter(str(out_dcd), report_interval))
    simulation.reporters.append(
        app.StateDataReporter(
            str(out_csv),
            report_interval,
            step=True,
            potentialEnergy=True,
            kineticEnergy=True,
            temperature=True,
            speed=True,
        )
    )

    print(f"Running {steps} NVT steps at {temperature_k:.1f} K...")
    simulation.step(steps)
    print(f"Simulation finished. Trajectory: {out_dcd}, Scalars: {out_csv}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OpenMM Langevin NVT MD simulation.")
    parser.add_argument("--pdb", type=Path, required=True, help="Input PDB structure file.")
    parser.add_argument("--temperature", type=float, default=300.0, help="Target temperature (K).")
    parser.add_argument("--steps", type=int, default=10000, help="Total MD integration steps.")
    parser.add_argument("--timestep-fs", type=float, default=2.0, help="Integration timestep (fs).")
    parser.add_argument("--report-interval", type=int, default=500, help="Reporter stride.")
    parser.add_argument("--out-dcd", type=Path, default=Path("trajectory.dcd"), help="Output DCD trajectory.")
    parser.add_argument("--out-csv", type=Path, default=Path("md_scalars.csv"), help="Output CSV scalars.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_openmm_nvt(
        pdb_path=args.pdb,
        temperature_k=args.temperature,
        steps=args.steps,
        timestep_fs=args.timestep_fs,
        report_interval=args.report_interval,
        out_dcd=args.out_dcd,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    main()
