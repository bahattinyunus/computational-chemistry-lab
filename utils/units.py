"""Physical constants and energy/length unit converters for computational chemistry."""

from __future__ import annotations

# CODATA exact / recommended conversion factors
HARTREE_TO_EV: float = 27.211386245988
HARTREE_TO_KCAL_MOL: float = 627.5094740631
HARTREE_TO_KJ_MOL: float = 2625.4996394799
HARTREE_TO_CM_INV: float = 219474.63136320

BOHR_TO_ANGSTROM: float = 0.529177210903
ANGSTROM_TO_BOHR: float = 1.0 / BOHR_TO_ANGSTROM

_ENERGY_FACTORS_FROM_HARTREE: dict[str, float] = {
    "hartree": 1.0,
    "ev": HARTREE_TO_EV,
    "kcal/mol": HARTREE_TO_KCAL_MOL,
    "kj/mol": HARTREE_TO_KJ_MOL,
    "cm^-1": HARTREE_TO_CM_INV,
}


def hartree_to_ev(energy_hartree: float) -> float:
    """Convert energy from Hartree to electronvolts (eV)."""
    return energy_hartree * HARTREE_TO_EV


def ev_to_hartree(energy_ev: float) -> float:
    """Convert energy from electronvolts (eV) to Hartree."""
    return energy_ev / HARTREE_TO_EV


def hartree_to_kcal_mol(energy_hartree: float) -> float:
    """Convert energy from Hartree to kcal/mol."""
    return energy_hartree * HARTREE_TO_KCAL_MOL


def kcal_mol_to_hartree(energy_kcal_mol: float) -> float:
    """Convert energy from kcal/mol to Hartree."""
    return energy_kcal_mol / HARTREE_TO_KCAL_MOL


def hartree_to_kj_mol(energy_hartree: float) -> float:
    """Convert energy from Hartree to kJ/mol."""
    return energy_hartree * HARTREE_TO_KJ_MOL


def bohr_to_angstrom(length_bohr: float) -> float:
    """Convert length from Bohr radii to Angstroms."""
    return length_bohr * BOHR_TO_ANGSTROM


def angstrom_to_bohr(length_angstrom: float) -> float:
    """Convert length from Angstroms to Bohr radii."""
    return length_angstrom * ANGSTROM_TO_BOHR


def convert_energy(value: float, from_unit: str, to_unit: str) -> float:
    """Convert an energy value between supported units.

    Supported units (case-insensitive): ``hartree``, ``ev``, ``kcal/mol``,
    ``kj/mol``, ``cm^-1``.
    """
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()
    if src not in _ENERGY_FACTORS_FROM_HARTREE:
        supported = ", ".join(sorted(_ENERGY_FACTORS_FROM_HARTREE))
        raise ValueError(f"Unsupported source energy unit '{from_unit}'. Supported: {supported}")
    if dst not in _ENERGY_FACTORS_FROM_HARTREE:
        supported = ", ".join(sorted(_ENERGY_FACTORS_FROM_HARTREE))
        raise ValueError(f"Unsupported target energy unit '{to_unit}'. Supported: {supported}")

    hartree_value = value / _ENERGY_FACTORS_FROM_HARTREE[src]
    return hartree_value * _ENERGY_FACTORS_FROM_HARTREE[dst]
