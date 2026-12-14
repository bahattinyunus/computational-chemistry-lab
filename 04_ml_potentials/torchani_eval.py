"""Energy and atomic force evaluation using TorchANI (ANI-2x)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import hartree_to_ev, hartree_to_kcal_mol
from utils.xyz_io import read_xyz


def evaluate_torchani(
    xyz_path: str | Path,
    device: str = "auto",
) -> dict[str, object]:
    """Evaluate single-point energy and atomic forces with ANI-2x."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for TorchANI.") from exc

    try:
        import torchani
    except ImportError as exc:
        raise ImportError(
            "TorchANI is required (`pip install torchani`)."
        ) from exc

    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    molecule = read_xyz(xyz_path)
    model = torchani.models.ANI2x(periodic_table_index=False).to(torch_device)

    species = model.species_to_tensor(molecule.symbols).unsqueeze(0).to(torch_device)
    coordinates = torch.tensor(
        molecule.coords[None, ...],
        dtype=torch.float32,
        device=torch_device,
        requires_grad=True,
    )

    energy_ha = model((species, coordinates)).energies[0]
    forces_ha_per_ang = -torch.autograd.grad(energy_ha.sum(), coordinates)[0][0]
    forces_ev_per_ang = forces_ha_per_ang.detach().cpu().numpy() * hartree_to_ev(1.0)
    max_force_ev_ang = float(np.max(np.linalg.norm(forces_ev_per_ang, axis=1)))

    e_ha = float(energy_ha.item())
    return {
        "device": str(torch_device),
        "symbols": molecule.symbols,
        "energy_hartree": e_ha,
        "energy_ev": hartree_to_ev(e_ha),
        "energy_kcal_mol": hartree_to_kcal_mol(e_ha),
        "forces_ev_ang": forces_ev_per_ang,
        "max_force_ev_ang": max_force_ev_ang,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ANI-2x energy and forces on XYZ.")
    parser.add_argument("--xyz", type=Path, required=True, help="Input XYZ geometry file.")
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, or cuda.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    res = evaluate_torchani(args.xyz, device=args.device)
    print(f"Device          : {res['device']}")
    print(f"ANI-2x Energy   : {res['energy_hartree']:.6f} Hartree")
    print(f"                : {res['energy_ev']:.4f} eV ({res['energy_kcal_mol']:.2f} kcal/mol)")
    print(f"Max Atomic Force: {res['max_force_ev_ang']:.5f} eV/A")


if __name__ == "__main__":
    main()
