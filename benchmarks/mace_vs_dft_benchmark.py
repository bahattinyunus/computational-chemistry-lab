"""Unified wall-clock and energy benchmark across PySCF, gpu4pyscf, TorchANI, and MACE."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import ev_to_hartree, hartree_to_kcal_mol
from utils.xyz_io import read_xyz, xyz_to_pyscf_atoms


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _bench_pyscf(xyz_path: Path, xc: str, basis: str, use_gpu: bool) -> dict[str, object]:
    from pyscf import dft, gto

    mol_data = read_xyz(xyz_path)
    mol = gto.M(
        atom=xyz_to_pyscf_atoms(mol_data.symbols, mol_data.coords),
        basis=basis,
        verbose=0,
    )
    mf = dft.RKS(mol)
    mf.xc = xc
    if use_gpu:
        mf = mf.to_gpu()

    t0 = time.perf_counter()
    energy_ha = float(mf.kernel())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "energy_hartree": energy_ha,
        "energy_kcal_mol": hartree_to_kcal_mol(energy_ha),
        "runtime_ms": round(elapsed_ms, 2),
    }


def _bench_torchani(xyz_path: Path) -> dict[str, object]:
    import torch
    import torchani

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mol_data = read_xyz(xyz_path)
    model = torchani.models.ANI2x(periodic_table_index=False).to(device)
    species = model.species_to_tensor(mol_data.symbols).unsqueeze(0).to(device)
    coords = torch.tensor(mol_data.coords[None, ...], dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        energy_ha = float(model((species, coords)).energies[0].item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "energy_hartree": energy_ha,
        "energy_kcal_mol": hartree_to_kcal_mol(energy_ha),
        "runtime_ms": round(elapsed_ms, 2),
        "device": str(device),
    }


def _bench_mace(xyz_path: Path) -> dict[str, object]:
    import torch
    from ase.io import read
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    atoms = read(str(xyz_path))
    atoms.calc = mace_mp(model="medium", device=device, default_dtype="float32")

    t0 = time.perf_counter()
    energy_ev = float(atoms.get_potential_energy())
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    energy_ha = ev_to_hartree(energy_ev)

    return {
        "energy_hartree": energy_ha,
        "energy_kcal_mol": hartree_to_kcal_mol(energy_ha),
        "runtime_ms": round(elapsed_ms, 2),
        "device": device,
    }


def run_benchmark_suite(
    data_dir: Path,
    xc: str = "b3lyp",
    basis: str = "6-31g(d)",
) -> list[dict[str, object]]:
    """Run all available computational engines across XYZ molecules in ``data_dir``."""
    xyz_files = sorted(data_dir.glob("*.xyz"))
    if not xyz_files:
        raise FileNotFoundError(f"No .xyz files found in '{data_dir}'.")

    has_pyscf = _has_package("pyscf")
    has_gpu4pyscf = has_pyscf and _has_package("gpu4pyscf")
    has_torchani = _has_package("torchani") and _has_package("torch")
    has_mace = _has_package("mace") and _has_package("ase") and _has_package("torch")

    engines: list[tuple[str, bool]] = [
        ("pyscf_cpu", has_pyscf),
        ("gpu4pyscf", has_gpu4pyscf),
        ("torchani", has_torchani),
        ("mace", has_mace),
    ]

    available = [name for name, ok in engines if ok]
    skipped = [name for name, ok in engines if not ok]
    print(f"Available engines : {available or ['none']}")
    print(f"Skipped engines   : {skipped or ['none']}")

    results: list[dict[str, object]] = []
    for xyz_path in xyz_files:
        mol_data = read_xyz(xyz_path)
        entry: dict[str, object] = {
            "molecule": xyz_path.stem,
            "num_atoms": mol_data.num_atoms,
            "engines": {},
        }
        for engine_name, is_ready in engines:
            if not is_ready:
                continue
            try:
                if engine_name == "pyscf_cpu":
                    out = _bench_pyscf(xyz_path, xc=xc, basis=basis, use_gpu=False)
                elif engine_name == "gpu4pyscf":
                    out = _bench_pyscf(xyz_path, xc=xc, basis=basis, use_gpu=True)
                elif engine_name == "torchani":
                    out = _bench_torchani(xyz_path)
                else:
                    out = _bench_mace(xyz_path)
                entry["engines"][engine_name] = out
            except Exception as exc:
                entry["engines"][engine_name] = {"error": str(exc)}
        results.append(entry)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark DFT vs ML potentials across data/*.xyz.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Directory with .xyz files.")
    parser.add_argument("--xc", default="b3lyp", help="DFT functional.")
    parser.add_argument("--basis", default="6-31g(d)", help="DFT basis set.")
    parser.add_argument("--out-json", type=Path, help="Optional JSON report path.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    results = run_benchmark_suite(args.data_dir, xc=args.xc, basis=args.basis)
    for row in results:
        print(f"\n[{row['molecule']}] ({row['num_atoms']} atoms)")
        if not row["engines"]:
            print("  No engines installed in current environment.")
            continue
        for eng, stats in row["engines"].items():
            if "error" in stats:
                print(f"  {eng:<10s}: ERROR ({stats['error']})")
            else:
                print(
                    f"  {eng:<10s}: {stats['runtime_ms']:8.2f} ms | "
                    f"E = {stats['energy_hartree']:.6f} Ha"
                )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report to {args.out_json}")


if __name__ == "__main__":
    main()
