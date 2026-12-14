"""Single-point Hartree-Fock / DFT electronic structure calculations via PySCF."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import hartree_to_ev
from utils.xyz_io import read_xyz, xyz_to_pyscf_atoms


def _require_pyscf():
    try:
        from pyscf import dft, gto, scf
    except ImportError as exc:
        raise ImportError(
            "PySCF is required for quantum chemistry calculations. "
            "Install via `pip install pyscf` or `conda install -c conda-forge pyscf`."
        ) from exc
    return gto, scf, dft


def run_single_point(
    xyz_path: str | Path,
    method: str = "rks",
    xc: str = "b3lyp",
    basis: str = "6-31g(d)",
    charge: int = 0,
    spin: int = 0,
    use_gpu: bool = False,
) -> dict[str, object]:
    """Run an SCF single-point calculation on an XYZ geometry."""
    gto, scf, dft = _require_pyscf()
    molecule = read_xyz(xyz_path)
    mol = gto.M(
        atom=xyz_to_pyscf_atoms(molecule.symbols, molecule.coords),
        basis=basis,
        charge=charge,
        spin=spin,
        verbose=0,
    )

    method_key = method.lower()
    if method_key == "rhf":
        mf = scf.RHF(mol)
    elif method_key == "uhf":
        mf = scf.UHF(mol)
    elif method_key == "rks":
        mf = dft.RKS(mol)
        mf.xc = xc
    elif method_key == "uks":
        mf = dft.UKS(mol)
        mf.xc = xc
    else:
        raise ValueError(f"Unsupported SCF method '{method}'. Choose rhf, uhf, rks, or uks.")

    if use_gpu:
        try:
            mf = mf.to_gpu()
        except Exception as exc:
            raise RuntimeError(
                "Requested --gpu acceleration, but gpu4pyscf could not initialize on this system."
            ) from exc

    total_energy = float(mf.kernel())
    if not mf.converged:
        print("Warning: SCF did not fully converge.", file=sys.stderr)

    # Extract HOMO/LUMO for closed-shell or alpha spin channel
    mo_energy = mf.mo_energy[0] if isinstance(mf.mo_energy, tuple) else mf.mo_energy
    mo_occ = mf.mo_occ[0] if isinstance(mf.mo_occ, tuple) else mf.mo_occ
    occ_indices = np.where(np.asarray(mo_occ) > 0)[0]
    homo_idx = int(occ_indices[-1])
    homo_ev = hartree_to_ev(float(mo_energy[homo_idx]))
    lumo_ev = (
        hartree_to_ev(float(mo_energy[homo_idx + 1]))
        if homo_idx + 1 < len(mo_energy)
        else float("nan")
    )
    gap_ev = lumo_ev - homo_ev if not np.isnan(lumo_ev) else float("nan")

    dipole_debye = np.asarray(mf.dip_moment(verbose=0), dtype=float)
    _, mulliken_charges = mf.mulliken_pop(verbose=0)

    return {
        "symbols": molecule.symbols,
        "total_energy_hartree": total_energy,
        "total_energy_ev": hartree_to_ev(total_energy),
        "homo_ev": homo_ev,
        "lumo_ev": lumo_ev,
        "gap_ev": gap_ev,
        "dipole_debye": dipole_debye,
        "dipole_norm_debye": float(np.linalg.norm(dipole_debye)),
        "mulliken_charges": np.asarray(mulliken_charges, dtype=float),
        "converged": bool(mf.converged),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PySCF HF/DFT single-point energy.")
    parser.add_argument("--xyz", type=Path, required=True, help="Input XYZ geometry file.")
    parser.add_argument(
        "--method",
        choices=["rhf", "uhf", "rks", "uks"],
        default="rks",
        help="Electronic structure method.",
    )
    parser.add_argument("--xc", default="b3lyp", help="DFT exchange-correlation functional.")
    parser.add_argument("--basis", default="6-31g(d)", help="Gaussian basis set.")
    parser.add_argument("--charge", type=int, default=0, help="Total molecular charge.")
    parser.add_argument("--spin", type=int, default=0, help="Number of unpaired electrons (2S).")
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA acceleration via gpu4pyscf.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    res = run_single_point(
        xyz_path=args.xyz,
        method=args.method,
        xc=args.xc,
        basis=args.basis,
        charge=args.charge,
        spin=args.spin,
        use_gpu=args.gpu,
    )
    print(f"Converged           : {res['converged']}")
    print(f"Total Energy        : {res['total_energy_hartree']:.6f} Hartree ({res['total_energy_ev']:.4f} eV)")
    print(f"HOMO                : {res['homo_ev']:.3f} eV")
    print(f"LUMO                : {res['lumo_ev']:.3f} eV")
    print(f"HOMO-LUMO Gap       : {res['gap_ev']:.3f} eV")
    print(f"Dipole Norm         : {res['dipole_norm_debye']:.4f} Debye")
    print("Mulliken Charges    :")
    for sym, q in zip(res["symbols"], res["mulliken_charges"]):
        print(f"  {sym:<3s} {q:+.4f}")


if __name__ == "__main__":
    main()
