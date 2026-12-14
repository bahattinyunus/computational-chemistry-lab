"""Pure-Python/NumPy XYZ molecular geometry I/O and structural utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# Standard atomic masses (IUPAC, g/mol) for common elements in organic/inorganic systems
ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008,
    "He": 4.0026,
    "Li": 6.94,
    "Be": 9.0122,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Ne": 20.180,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.982,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.098,
    "Ca": 40.078,
    "Fe": 55.845,
    "Cu": 63.546,
    "Zn": 65.38,
    "Br": 79.904,
    "I": 126.90,
}


@dataclass
class Molecule:
    """In-memory representation of a Cartesian molecular structure."""

    symbols: list[str]
    coords: np.ndarray
    comment: str = ""

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError(f"coords must have shape (N, 3), got {self.coords.shape}")
        if len(self.symbols) != self.coords.shape[0]:
            raise ValueError(
                f"Length of symbols ({len(self.symbols)}) must match number of atoms ({self.coords.shape[0]})"
            )

    @property
    def num_atoms(self) -> int:
        """Return the number of atoms in the molecule."""
        return len(self.symbols)


def read_xyz(path: str | Path) -> Molecule:
    """Read a single-frame XYZ file and return a :class:`Molecule`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"Invalid XYZ file '{path}': fewer than 2 header lines.")

    try:
        n_atoms = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid atom count in XYZ header '{lines[0]}'.") from exc

    comment = lines[1].strip()
    atom_lines = [line.strip() for line in lines[2 : 2 + n_atoms] if line.strip()]
    if len(atom_lines) != n_atoms:
        raise ValueError(
            f"XYZ file '{path}' declared {n_atoms} atoms, found {len(atom_lines)} coordinate lines."
        )

    symbols: list[str] = []
    coords = np.zeros((n_atoms, 3), dtype=float)
    for idx, line in enumerate(atom_lines):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed atom line {idx + 3} in '{path}': '{line}'")
        symbols.append(parts[0].capitalize())
        coords[idx] = [float(parts[1]), float(parts[2]), float(parts[3])]

    return Molecule(symbols=symbols, coords=coords, comment=comment)


def write_xyz(
    path: str | Path,
    symbols: Sequence[str],
    coords: np.ndarray,
    comment: str = "",
) -> Path:
    """Write atomic symbols and Cartesian coordinates (Angstrom) to an XYZ file."""
    coords_arr = np.asarray(coords, dtype=float)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords_arr.shape}")
    if len(symbols) != coords_arr.shape[0]:
        raise ValueError("Number of symbols must match number of coordinate rows.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(symbols)), comment]
    for sym, (x, y, z) in zip(symbols, coords_arr):
        lines.append(f"{sym:<3s} {x:14.8f} {y:14.8f} {z:14.8f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def xyz_to_pyscf_atoms(symbols: Sequence[str], coords: np.ndarray) -> str:
    """Format atomic symbols and Angstrom coordinates into a PySCF atom string."""
    coords_arr = np.asarray(coords, dtype=float)
    if len(symbols) != coords_arr.shape[0]:
        raise ValueError("Number of symbols must match number of coordinates.")
    return "\n".join(
        f"{sym} {x:.6f} {y:.6f} {z:.6f}" for sym, (x, y, z) in zip(symbols, coords_arr)
    )


def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute the symmetric (N, N) pairwise Euclidean distance matrix."""
    coords_arr = np.asarray(coords, dtype=float)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords_arr.shape}")
    diff = coords_arr[:, None, :] - coords_arr[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def compute_center_of_mass(symbols: Sequence[str], coords: np.ndarray) -> np.ndarray:
    """Compute the mass-weighted center of mass in Angstroms."""
    coords_arr = np.asarray(coords, dtype=float)
    if len(symbols) != coords_arr.shape[0]:
        raise ValueError("Number of symbols must match number of coordinates.")
    masses = np.array([ATOMIC_MASSES.get(sym.capitalize(), 12.0) for sym in symbols], dtype=float)
    return (masses[:, None] * coords_arr).sum(axis=0) / masses.sum()


def compute_kabsch_rmsd(coords_p: np.ndarray, coords_q: np.ndarray) -> float:
    """Compute optimal superposition RMSD between two (N, 3) coordinate arrays via Kabsch SVD."""
    p = np.asarray(coords_p, dtype=float)
    q = np.asarray(coords_q, dtype=float)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {p.shape} and {q.shape}")
    if p.shape[0] == 0:
        raise ValueError("Cannot compute RMSD for empty coordinate arrays.")

    p_centered = p - p.mean(axis=0)
    q_centered = q - q.mean(axis=0)

    covariance = p_centered.T @ q_centered
    u, _, vt = np.linalg.svd(covariance)

    # Ensure a proper right-handed rotation (det = +1) rather than a reflection
    if np.linalg.det(u @ vt) < 0.0:
        u[:, -1] *= -1.0

    rotation = u @ vt
    p_aligned = p_centered @ rotation
    diff = p_aligned - q_centered
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
