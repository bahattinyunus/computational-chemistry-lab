"""DFT geometry optimization in internal coordinates using PySCF + geomeTRIC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import BOHR_TO_ANGSTROM, hartree_to_ev
from utils.xyz_io import read_xyz, write_xyz, xyz_to_pyscf_atoms


def optimize_geometry(
    xyz_path: str | Path,
    xc: str = "b3lyp",
    basis: str = "6-31g(d)",
    charge: int = 0,
    spin: int = 0,
    maxsteps: int = 100,
    use_gpu: bool = False,
) -> tuple[list[str], np.ndarray, float]:
    """Optimize molecular geometry with PySCF DFT + geomeTRIC."""
    try:
        from pyscf import dft, gto
        from pyscf.geomopt.geometric_solver import optimize
    except ImportError as exc:
        raise ImportError(
            "Both PySCF and geomeTRIC are required for geometry optimization. "
            "Install via `pip install pyscf geometric`."
        ) from exc

    molecule = read_xyz(xyz_path)
    mol = gto.M(
        atom=xyz_to_pyscf_atoms(molecule.symbols, molecule.coords),
        basis=basis,
        charge=charge,
        spin=spin,
        verbose=0,
    )

    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf.xc = xc
    if use_gpu:
        mf = mf.to_gpu()

    mol_opt = optimize(mf, maxsteps=maxsteps)
    opt_coords_angstrom = mol_opt.atom_coords() * BOHR_TO_ANGSTROM
    opt_symbols = [mol_opt.atom_symbol(i) for i in range(mol_opt.natm)]

    mf_final = dft.RKS(mol_opt) if spin == 0 else dft.UKS(mol_opt)
    mf_final.xc = xc
    if use_gpu:
        mf_final = mf_final.to_gpu()
    final_energy = float(mf_final.kernel())
    return opt_symbols, np.asarray(opt_coords_angstrom, dtype=float), final_energy


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimize geometry with PySCF + geomeTRIC.")
    parser.add_argument("--xyz", type=Path, required=True, help="Initial XYZ file.")
    parser.add_argument("--xc", default="b3lyp", help="DFT exchange-correlation functional.")
    parser.add_argument("--basis", default="6-31g(d)", help="Gaussian basis set.")
    parser.add_argument("--charge", type=int, default=0, help="Total molecular charge.")
    parser.add_argument("--spin", type=int, default=0, help="Unpaired electrons (2S).")
    parser.add_argument("--maxsteps", type=int, default=100, help="Maximum optimization steps.")
    parser.add_argument("--out", type=Path, default=Path("optimized.xyz"), help="Output XYZ path.")
    parser.add_argument("--gpu", action="store_true", help="Enable gpu4pyscf CUDA acceleration.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    symbols, coords, energy = optimize_geometry(
        xyz_path=args.xyz,
        xc=args.xc,
        basis=args.basis,
        charge=args.charge,
        spin=args.spin,
        maxsteps=args.maxsteps,
        use_gpu=args.gpu,
    )
    write_xyz(args.out, symbols, coords, comment=f"Optimized {args.xc}/{args.basis}: E={energy:.6f} Ha")
    print(f"Optimized Energy : {energy:.6f} Hartree ({hartree_to_ev(energy):.4f} eV)")
    print(f"Saved Geometry   : {args.out}")


if __name__ == "__main__":
    main()
