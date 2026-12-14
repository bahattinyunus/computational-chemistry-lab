"""Harmonic vibrational frequency, thermochemistry, and Lorentzian IR spectrum plotting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.units import hartree_to_kcal_mol
from utils.xyz_io import read_xyz, xyz_to_pyscf_atoms


def lorentzian_broadening(
    frequencies: Sequence[float],
    intensities: Sequence[float] | None = None,
    grid: np.ndarray | None = None,
    fwhm: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Lorentzian line-shape broadening to discrete vibrational modes.

    Returns ``(wavenumber_grid, broadened_intensity)``.
    """
    freqs = np.asarray(frequencies, dtype=float)
    if freqs.ndim != 1 or freqs.size == 0:
        raise ValueError("frequencies must be a non-empty 1D sequence.")
    if fwhm <= 0:
        raise ValueError("fwhm must be positive.")

    amps = np.ones_like(freqs) if intensities is None else np.asarray(intensities, dtype=float)
    if amps.shape != freqs.shape:
        raise ValueError("intensities must have the same length as frequencies.")

    if grid is None:
        grid_arr = np.linspace(400.0, 4000.0, 1800)
    else:
        grid_arr = np.asarray(grid, dtype=float)

    gamma = fwhm / 2.0
    # Vectorized Lorentzian sum: I(nu) = sum_k A_k * gamma^2 / ((nu - nu_k)^2 + gamma^2)
    diff = grid_arr[:, None] - freqs[None, :]
    lorentz = (gamma ** 2) / (diff ** 2 + gamma ** 2)
    spectrum = lorentz @ amps
    return grid_arr, spectrum


def plot_ir_spectrum(
    frequencies: Sequence[float],
    intensities: Sequence[float] | None,
    out_path: str | Path,
    fwhm: float = 20.0,
    title: str = "Simulated IR Spectrum",
) -> Path:
    """Render a broadened IR spectrum (inverted wavenumber axis) to an image file."""
    grid, spectrum = lorentzian_broadening(frequencies, intensities, fwhm=fwhm)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(grid, spectrum, color="#1f4e78", linewidth=1.6)
    ax.fill_between(grid, 0.0, spectrum, color="#1f4e78", alpha=0.18)
    ax.invert_xaxis()
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Relative Intensity (a.u.)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(target)
    plt.close(fig)
    return target


def run_vibrational_analysis(
    xyz_path: str | Path,
    xc: str = "b3lyp",
    basis: str = "6-31g(d)",
    temperature: float = 298.15,
    pressure: float = 101325.0,
) -> dict[str, object]:
    """Compute PySCF analytical Hessian, harmonic frequencies, and ideal-gas thermochemistry."""
    try:
        from pyscf import dft, gto
        from pyscf.hessian import thermo
    except ImportError as exc:
        raise ImportError(
            "PySCF is required for Hessian and thermochemistry calculations (`pip install pyscf`)."
        ) from exc

    molecule = read_xyz(xyz_path)
    mol = gto.M(
        atom=xyz_to_pyscf_atoms(molecule.symbols, molecule.coords),
        basis=basis,
        verbose=0,
    )
    mf = dft.RKS(mol)
    mf.xc = xc
    e_elec = float(mf.kernel())

    hessian = mf.Hessian().kernel()
    freq_info = thermo.harmonic_analysis(mol, hessian)
    thermo_info = thermo.thermo(mf, freq_info["freq_au"], temperature, pressure)

    freqs_cm = np.asarray(freq_info["freq_wavenumber"], dtype=float)
    zpe_ha = float(thermo_info["ZPE"][0])
    enthalpy_ha = float(thermo_info["H_tot"][0])
    gibbs_ha = float(thermo_info["G_tot"][0])
    entropy_ha_per_k = float(thermo_info["S_tot"][0])

    return {
        "e_elec_hartree": e_elec,
        "frequencies_cm_inv": freqs_cm,
        "zpe_hartree": zpe_ha,
        "enthalpy_hartree": enthalpy_ha,
        "gibbs_hartree": gibbs_ha,
        "entropy_hartree_per_k": entropy_ha_per_k,
        "temperature_k": temperature,
        "pressure_pa": pressure,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Harmonic frequencies & thermochemistry via PySCF.")
    parser.add_argument("--xyz", type=Path, required=True, help="Input (preferably optimized) XYZ.")
    parser.add_argument("--xc", default="b3lyp", help="DFT exchange-correlation functional.")
    parser.add_argument("--basis", default="6-31g(d)", help="Gaussian basis set.")
    parser.add_argument("--temperature", type=float, default=298.15, help="Temperature (K).")
    parser.add_argument("--pressure", type=float, default=101325.0, help="Pressure (Pa).")
    parser.add_argument("--ir-plot", type=Path, help="Optional output PNG path for IR spectrum.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    res = run_vibrational_analysis(
        xyz_path=args.xyz,
        xc=args.xc,
        basis=args.basis,
        temperature=args.temperature,
        pressure=args.pressure,
    )
    freqs = res["frequencies_cm_inv"]
    print(f"Electronic Energy   : {res['e_elec_hartree']:.6f} Hartree")
    print(f"ZPE                 : {res['zpe_hartree']:.6f} Hartree ({hartree_to_kcal_mol(res['zpe_hartree']):.2f} kcal/mol)")
    print(f"Enthalpy (H)        : {res['enthalpy_hartree']:.6f} Hartree")
    print(f"Gibbs Free Energy G : {res['gibbs_hartree']:.6f} Hartree")
    print("Harmonic Frequencies (cm^-1):")
    print("  " + ", ".join(f"{f:.1f}" for f in freqs))

    if args.ir_plot:
        real_freqs = freqs[freqs > 0]
        if real_freqs.size > 0:
            plot_ir_spectrum(real_freqs, None, args.ir_plot)
            print(f"Saved IR Spectrum   : {args.ir_plot}")


if __name__ == "__main__":
    main()
