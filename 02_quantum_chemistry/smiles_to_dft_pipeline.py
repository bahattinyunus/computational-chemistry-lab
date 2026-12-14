"""End-to-end SMILES -> RDKit 3D conformer -> PySCF DFT pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import HARTREE_TO_EV
from utils.xyz_io import xyz_to_pyscf_atoms

DEFAULT_CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def run_smiles_to_dft(
    smiles: str = DEFAULT_CAFFEINE_SMILES,
    xc: str = "b3lyp",
    basis: str = "6-31g(d)",
) -> dict[str, float]:
    """Generate a 3D conformer with RDKit and evaluate DFT energy + HOMO-LUMO gap with PySCF."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError("RDKit is required (`conda install -c conda-forge rdkit`).") from exc

    try:
        from pyscf import dft, gto
    except ImportError as exc:
        raise ImportError("PySCF is required (`pip install pyscf`).") from exc

    mol_base = Chem.MolFromSmiles(smiles)
    if mol_base is None:
        raise ValueError(f"Invalid SMILES string: '{smiles}'")

    mol_rdkit = Chem.AddHs(mol_base)
    AllChem.EmbedMolecule(mol_rdkit, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol_rdkit)

    conf = mol_rdkit.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol_rdkit.GetAtoms()]
    coords = [
        [conf.GetAtomPosition(atom.GetIdx()).x,
         conf.GetAtomPosition(atom.GetIdx()).y,
         conf.GetAtomPosition(atom.GetIdx()).z]
        for atom in mol_rdkit.GetAtoms()
    ]

    mol_qm = gto.M(atom=xyz_to_pyscf_atoms(symbols, coords), basis=basis, verbose=0)
    mf = dft.RKS(mol_qm)
    mf.xc = xc
    total_energy = float(mf.kernel())

    homo_idx = mol_qm.nelectron // 2 - 1
    lumo_idx = homo_idx + 1
    homo_ev = float(mf.mo_energy[homo_idx]) * HARTREE_TO_EV
    lumo_ev = float(mf.mo_energy[lumo_idx]) * HARTREE_TO_EV
    gap_ev = lumo_ev - homo_ev

    return {
        "total_energy_hartree": total_energy,
        "homo_ev": homo_ev,
        "lumo_ev": lumo_ev,
        "gap_ev": gap_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SMILES -> RDKit 3D -> PySCF DFT pipeline.")
    parser.add_argument("--smiles", default=DEFAULT_CAFFEINE_SMILES, help="Input SMILES string.")
    parser.add_argument("--xc", default="b3lyp", help="DFT exchange-correlation functional.")
    parser.add_argument("--basis", default="6-31g(d)", help="Gaussian basis set.")
    args = parser.parse_args()

    result = run_smiles_to_dft(smiles=args.smiles, xc=args.xc, basis=args.basis)
    print(f"SMILES              : {args.smiles}")
    print(f"Toplam DFT Enerjisi : {result['total_energy_hartree']:.6f} Hartree")
    print(f"HOMO Enerjisi       : {result['homo_ev']:.3f} eV")
    print(f"LUMO Enerjisi       : {result['lumo_ev']:.3f} eV")
    print(f"HOMO-LUMO Boşluğu   : {result['gap_ev']:.3f} eV")


if __name__ == "__main__":
    main()
