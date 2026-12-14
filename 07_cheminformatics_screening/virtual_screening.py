"""Cheminformatics descriptors, Lipinski filtering, QED, and Morgan Tanimoto similarity."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULT_SMI_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_molecules.smi"


def load_smiles_file(smi_path: str | Path) -> list[tuple[str, str]]:
    """Read tab- or whitespace-separated SMILES and molecule names from a .smi file."""
    entries: list[tuple[str, str]] = []
    for idx, raw_line in enumerate(Path(smi_path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        smiles = parts[0]
        name = parts[1].strip() if len(parts) > 1 else f"mol_{idx}"
        entries.append((smiles, name))
    return entries


def screen_molecules(smi_path: str | Path) -> tuple[list[dict[str, object]], np.ndarray]:
    """Compute Lipinski descriptors, QED, and pairwise ECFP4 Tanimoto similarity matrix."""
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for virtual screening (`conda install -c conda-forge rdkit`)."
        ) from exc

    entries = load_smiles_file(smi_path)
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    records: list[dict[str, object]] = []
    fingerprints = []

    for smiles, name in entries:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        hbd = int(Descriptors.NumHDonors(mol))
        hba = int(Descriptors.NumHAcceptors(mol))
        tpsa = float(Descriptors.TPSA(mol))
        qed_score = float(QED.qed(mol))

        violations = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
        records.append(
            {
                "name": name,
                "smiles": smiles,
                "mw": round(mw, 2),
                "logp": round(logp, 3),
                "hbd": hbd,
                "hba": hba,
                "tpsa": round(tpsa, 2),
                "qed": round(qed_score, 3),
                "lipinski_pass": violations <= 1,
            }
        )
        fingerprints.append(fp_gen.GetFingerprint(mol))

    n_mols = len(fingerprints)
    tanimoto = np.eye(n_mols, dtype=float)
    for i in range(n_mols):
        for j in range(i + 1, n_mols):
            sim = float(DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j]))
            tanimoto[i, j] = sim
            tanimoto[j, i] = sim

    return records, tanimoto


def write_screening_csv(records: list[dict[str, object]], out_csv: str | Path) -> Path:
    """Export virtual screening descriptor records to a CSV file."""
    target = Path(out_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        target.write_text("", encoding="utf-8")
        return target

    fieldnames = list(records[0].keys())
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return target


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RDKit virtual screening & Tanimoto analysis.")
    parser.add_argument("--smi", type=Path, default=DEFAULT_SMI_PATH, help="Input .smi file.")
    parser.add_argument("--out-csv", type=Path, help="Optional CSV output path.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    records, tanimoto = screen_molecules(args.smi)
    print(f"Screened {len(records)} molecules from {args.smi}")
    for rec in records:
        print(
            f"  {rec['name']:<14s} | MW={rec['mw']:6.2f} | LogP={rec['logp']:6.3f} "
            f"| QED={rec['qed']:.3f} | Lipinski={rec['lipinski_pass']}"
        )

    if len(records) >= 2:
        np.fill_diagonal(tanimoto, -1.0)
        i, j = np.unravel_index(int(np.argmax(tanimoto)), tanimoto.shape)
        print(
            f"Most similar pair: {records[i]['name']} <-> {records[j]['name']} "
            f"(Tanimoto = {tanimoto[i, j]:.3f})"
        )

    if args.out_csv:
        write_screening_csv(records, args.out_csv)
        print(f"Saved CSV to {args.out_csv}")


if __name__ == "__main__":
    main()
