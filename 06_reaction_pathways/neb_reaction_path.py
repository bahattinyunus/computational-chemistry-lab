"""Climbing-Image Nudged Elastic Band (CI-NEB) transition state pathway solver using ASE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import HARTREE_TO_EV, HARTREE_TO_KCAL_MOL

EV_TO_KCAL_MOL = HARTREE_TO_KCAL_MOL / HARTREE_TO_EV


def _make_calculator(backend: str):
    key = backend.lower()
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
    raise ValueError(f"Unsupported NEB calculator '{backend}'. Choose emt, mace, or xtb.")


def run_neb_pathway(
    reactant_xyz: str | Path,
    product_xyz: str | Path,
    n_intermediate_images: int = 5,
    calculator: str = "emt",
    fmax: float = 0.05,
    climb: bool = True,
    plot_path: str | Path | None = None,
) -> dict[str, object]:
    """Optimize a minimum-energy reaction pathway with ASE NEB."""
    try:
        from ase.io import read
        from ase.mep import NEB
        from ase.optimize import LBFGS
    except ImportError as exc:
        raise ImportError("ASE is required (`pip install ase`).") from exc

    initial = read(str(reactant_xyz))
    final = read(str(product_xyz))
    initial.calc = _make_calculator(calculator)
    final.calc = _make_calculator(calculator)

    images = [initial]
    for _ in range(n_intermediate_images):
        img = initial.copy()
        img.calc = _make_calculator(calculator)
        images.append(img)
    images.append(final)

    neb = NEB(images, climb=climb, allow_shared_calculator=False)
    neb.interpolate(method="idpp")

    optimizer = LBFGS(neb, logfile=None)
    optimizer.run(fmax=fmax)

    energies_ev = np.array([img.get_potential_energy() for img in images], dtype=float)
    rel_ev = energies_ev - energies_ev[0]
    rel_kcal = rel_ev * EV_TO_KCAL_MOL

    forward_barrier_ev = float(np.max(rel_ev))
    reverse_barrier_ev = float(np.max(energies_ev) - energies_ev[-1])

    if plot_path is not None:
        target = Path(plot_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        coord = np.linspace(0.0, 1.0, len(images))
        fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
        ax.plot(coord, rel_kcal, "o-", color="#b03a2e", linewidth=2.0)
        ax.set_xlabel("Reaction Coordinate")
        ax.set_ylabel("Relative Energy (kcal/mol)")
        ax.set_title("CI-NEB Minimum Energy Pathway")
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(target)
        plt.close(fig)

    return {
        "energies_ev": energies_ev,
        "relative_energies_kcal_mol": rel_kcal,
        "forward_barrier_ev": forward_barrier_ev,
        "forward_barrier_kcal_mol": forward_barrier_ev * EV_TO_KCAL_MOL,
        "reverse_barrier_ev": reverse_barrier_ev,
        "reverse_barrier_kcal_mol": reverse_barrier_ev * EV_TO_KCAL_MOL,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ASE CI-NEB reaction pathway search.")
    parser.add_argument("--reactant", type=Path, required=True, help="Reactant XYZ file.")
    parser.add_argument("--product", type=Path, required=True, help="Product XYZ file.")
    parser.add_argument("--images", type=int, default=5, help="Number of intermediate NEB images.")
    parser.add_argument(
        "--calculator",
        choices=["emt", "mace", "xtb"],
        default="emt",
        help="ASE calculator backend.",
    )
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence threshold (eV/A).")
    parser.add_argument("--no-climb", action="store_true", help="Disable climbing image.")
    parser.add_argument("--plot", type=Path, help="Optional PNG path for reaction profile.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    res = run_neb_pathway(
        reactant_xyz=args.reactant,
        product_xyz=args.product,
        n_intermediate_images=args.images,
        calculator=args.calculator,
        fmax=args.fmax,
        climb=not args.no_climb,
        plot_path=args.plot,
    )
    print(
        f"Forward Barrier (Ea) : {res['forward_barrier_ev']:.4f} eV "
        f"({res['forward_barrier_kcal_mol']:.2f} kcal/mol)"
    )
    print(
        f"Reverse Barrier      : {res['reverse_barrier_ev']:.4f} eV "
        f"({res['reverse_barrier_kcal_mol']:.2f} kcal/mol)"
    )


if __name__ == "__main__":
    main()
