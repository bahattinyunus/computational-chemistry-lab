"""Molecular representation, 3D conformer generation (RDKit), and Z-matrix conversion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.xyz_io import read_xyz, write_xyz


def _require_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for SMILES-to-3D conformer generation. "
            "Install via Conda (`conda install -c conda-forge rdkit`) or `pip install rdkit`."
        ) from exc
    return Chem, AllChem


def _bond_angle_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute bond angle p1-p2-p3 in degrees."""
    v1 = p1 - p2
    v2 = p3 - p2
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _dihedral_angle_deg(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> float:
    """Compute signed dihedral (torsion) angle p1-p2-p3-p4 in degrees [-180, 180]."""
    b0 = -1.0 * (p2 - p1)
    b1 = p3 - p2
    b2 = p4 - p3

    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-12:
        return 0.0
    b1_unit = b1 / b1_norm

    v = b0 - np.dot(b0, b1_unit) * b1_unit
    w = b2 - np.dot(b2, b1_unit) * b1_unit

    x = np.dot(v, w)
    y = np.dot(np.cross(b1_unit, v), w)
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return 0.0
    return float(np.degrees(np.arctan2(y, x)))


def cartesian_to_zmatrix(symbols: Sequence[str], coords: np.ndarray) -> str:
    """Convert Cartesian coordinates (N, 3) into a Z-matrix internal coordinate string.

    Uses sequential nearest-previous-atom connectivity so it runs in pure NumPy
    without requiring external cheminformatics libraries.
    """
    coords_arr = np.asarray(coords, dtype=float)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords_arr.shape}")
    n_atoms = len(symbols)
    if n_atoms != coords_arr.shape[0]:
        raise ValueError("Number of symbols must match coordinate rows.")
    if n_atoms == 0:
        return ""

    lines: list[str] = [f"{symbols[0]}"]
    if n_atoms >= 2:
        r10 = float(np.linalg.norm(coords_arr[1] - coords_arr[0]))
        lines.append(f"{symbols[1]:<3s}  1  {r10:10.6f}")

    if n_atoms >= 3:
        dists = [float(np.linalg.norm(coords_arr[2] - coords_arr[j])) for j in range(2)]
        b_idx = int(np.argmin(dists))
        a_idx = 1 - b_idx
        r = dists[b_idx]
        angle = _bond_angle_deg(coords_arr[2], coords_arr[b_idx], coords_arr[a_idx])
        lines.append(f"{symbols[2]:<3s}  {b_idx + 1}  {r:10.6f}  {a_idx + 1}  {angle:10.4f}")

    for i in range(3, n_atoms):
        dists = np.linalg.norm(coords_arr[:i] - coords_arr[i], axis=1)
        order = np.argsort(dists)
        b_idx = int(order[0])
        # Pick angle reference closest to b_idx (excluding b_idx)
        dists_from_b = np.linalg.norm(coords_arr[:i] - coords_arr[b_idx], axis=1)
        dists_from_b[b_idx] = np.inf
        a_idx = int(np.argmin(dists_from_b))
        # Pick dihedral reference closest to a_idx (excluding b_idx, a_idx)
        dists_from_a = np.linalg.norm(coords_arr[:i] - coords_arr[a_idx], axis=1)
        dists_from_a[b_idx] = np.inf
        dists_from_a[a_idx] = np.inf
        d_idx = int(np.argmin(dists_from_a))

        r = float(dists[b_idx])
        angle = _bond_angle_deg(coords_arr[i], coords_arr[b_idx], coords_arr[a_idx])
        dihedral = _dihedral_angle_deg(
            coords_arr[i], coords_arr[b_idx], coords_arr[a_idx], coords_arr[d_idx]
        )
        lines.append(
            f"{symbols[i]:<3s}  {b_idx + 1}  {r:10.6f}  {a_idx + 1}  {angle:10.4f}  {d_idx + 1}  {dihedral:10.4f}"
        )

    return "\n".join(lines)


def smiles_to_3d_conformer(
    smiles: str,
    num_conformers: int = 10,
    force_field: str = "MMFF94",
    random_seed: int = 42,
) -> tuple[list[str], np.ndarray, float, object]:
    """Generate and optimize 3D conformers from a SMILES string using RDKit ETKDGv3.

    Returns ``(symbols, coords, lowest_energy_kcal_mol, rdkit_mol_best_conf)``.
    """
    Chem, AllChem = _require_rdkit()

    base_mol = Chem.MolFromSmiles(smiles)
    if base_mol is None:
        raise ValueError(f"Invalid SMILES string: '{smiles}'")

    mol = Chem.AddHs(base_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(1, num_conformers), params=params))
    if not conf_ids:
        raise RuntimeError(f"ETKDGv3 failed to embed any 3D conformer for SMILES '{smiles}'.")

    ff_choice = force_field.strip().upper()
    energies: list[tuple[int, float]] = []

    if ff_choice == "MMFF94" and AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        for cid in conf_ids:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            ff.Minimize(maxIts=500)
            energies.append((cid, float(ff.CalcEnergy())))
    elif ff_choice in {"MMFF94", "UFF"}:
        for cid in conf_ids:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            ff.Minimize(maxIts=500)
            energies.append((cid, float(ff.CalcEnergy())))
    else:
        raise ValueError(f"Unsupported force_field '{force_field}'. Use 'MMFF94' or 'UFF'.")

    best_cid, best_energy = min(energies, key=lambda item: item[1])
    conf = mol.GetConformer(best_cid)

    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(mol.GetNumAtoms())],
        dtype=float,
    )

    # Keep only the lowest-energy conformer on a clean copy for SDF export
    best_mol = Chem.Mol(mol)
    best_mol.RemoveAllConformers()
    best_mol.AddConformer(conf, assignId=True)
    return symbols, coords, best_energy, best_mol


def write_sdf(path: str | Path, rdkit_mol: object) -> Path:
    """Write an RDKit molecule with 3D conformer to an SDF file."""
    Chem, _ = _require_rdkit()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_path))
    writer.write(rdkit_mol)
    writer.close()
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 3D conformers from SMILES (RDKit) or convert XYZ to Z-Matrix."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smiles", type=str, help="Input SMILES string.")
    group.add_argument("--xyz-in", type=Path, help="Input XYZ geometry file.")
    parser.add_argument("--num-confs", type=int, default=10, help="Number of ETKDGv3 conformers.")
    parser.add_argument(
        "--force-field",
        choices=["MMFF94", "UFF"],
        default="MMFF94",
        help="Force field for conformer optimization.",
    )
    parser.add_argument("--xyz-out", type=Path, help="Optional output XYZ path.")
    parser.add_argument("--sdf-out", type=Path, help="Optional output SDF path (requires --smiles).")
    parser.add_argument("--zmatrix", action="store_true", help="Print Z-matrix internal coordinates.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.smiles:
        symbols, coords, energy, best_mol = smiles_to_3d_conformer(
            args.smiles,
            num_conformers=args.num_confs,
            force_field=args.force_field,
        )
        print(f"SMILES          : {args.smiles}")
        print(f"Atoms           : {len(symbols)}")
        print(f"Force Field     : {args.force_field}")
        print(f"Lowest Energy   : {energy:.4f} kcal/mol")
        if args.xyz_out:
            write_xyz(args.xyz_out, symbols, coords, comment=f"SMILES: {args.smiles}")
            print(f"Saved XYZ       : {args.xyz_out}")
        if args.sdf_out:
            write_sdf(args.sdf_out, best_mol)
            print(f"Saved SDF       : {args.sdf_out}")
    else:
        mol = read_xyz(args.xyz_in)
        symbols, coords = mol.symbols, mol.coords
        print(f"Loaded XYZ      : {args.xyz_in} ({mol.num_atoms} atoms)")
        if args.xyz_out:
            write_xyz(args.xyz_out, symbols, coords, comment=mol.comment)
            print(f"Saved XYZ       : {args.xyz_out}")

    if args.zmatrix:
        print("\n--- Z-Matrix (Angstrom / Degrees) ---")
        print(cartesian_to_zmatrix(symbols, coords))


if __name__ == "__main__":
    main()
