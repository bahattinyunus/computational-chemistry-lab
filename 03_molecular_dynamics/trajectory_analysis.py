"""Trajectory analysis utilities: multi-frame XYZ reader, Kabsch RMSD, and RDF."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.xyz_io import compute_distance_matrix, compute_kabsch_rmsd


def read_xyz_trajectory(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read a multi-frame XYZ trajectory file into ``(symbols, frames)``.

    ``frames`` has shape ``(n_frames, n_atoms, 3)``.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty XYZ trajectory file: '{path}'")

    frames: list[np.ndarray] = []
    ref_symbols: list[str] | None = None
    idx = 0
    total_lines = len(lines)

    while idx < total_lines:
        if not lines[idx].strip():
            idx += 1
            continue
        n_atoms = int(lines[idx].strip())
        if idx + 2 + n_atoms > total_lines:
            raise ValueError(f"Truncated XYZ frame starting at line {idx + 1} in '{path}'.")

        symbols: list[str] = []
        coords = np.zeros((n_atoms, 3), dtype=float)
        for a_idx in range(n_atoms):
            parts = lines[idx + 2 + a_idx].split()
            symbols.append(parts[0].capitalize())
            coords[a_idx] = [float(parts[1]), float(parts[2]), float(parts[3])]

        if ref_symbols is None:
            ref_symbols = symbols
        elif symbols != ref_symbols:
            raise ValueError("Inconsistent atom symbols across trajectory frames.")

        frames.append(coords)
        idx += 2 + n_atoms

    if ref_symbols is None or not frames:
        raise ValueError(f"No valid frames parsed from '{path}'.")

    return ref_symbols, np.stack(frames, axis=0)


def compute_trajectory_rmsd(
    frames: np.ndarray,
    ref_frame_idx: int = 0,
) -> np.ndarray:
    """Compute Kabsch-aligned RMSD (Angstrom) for every frame relative to a reference frame."""
    frames_arr = np.asarray(frames, dtype=float)
    if frames_arr.ndim != 3 or frames_arr.shape[2] != 3:
        raise ValueError(f"frames must have shape (T, N, 3), got {frames_arr.shape}")
    ref = frames_arr[ref_frame_idx]
    return np.array([compute_kabsch_rmsd(frame, ref) for frame in frames_arr], dtype=float)


def compute_rdf(
    frames: np.ndarray,
    r_max: float = 6.0,
    n_bins: int = 60,
    box_volume: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the all-atom pair Radial Distribution Function g(r) over trajectory frames.

    Returns ``(bin_centers, g_r)``. If ``box_volume`` is omitted, a spherical
    volume of radius ``r_max`` is used for ideal-gas normalization.
    """
    frames_arr = np.asarray(frames, dtype=float)
    if frames_arr.ndim != 3 or frames_arr.shape[2] != 3:
        raise ValueError(f"frames must have shape (T, N, 3), got {frames_arr.shape}")
    if r_max <= 0 or n_bins <= 0:
        raise ValueError("r_max and n_bins must be positive.")

    n_frames, n_atoms, _ = frames_arr.shape
    if n_atoms < 2:
        raise ValueError("At least 2 atoms are required to compute RDF.")

    edges = np.linspace(0.0, r_max, n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(n_bins, dtype=float)

    triu_i, triu_j = np.triu_indices(n_atoms, k=1)
    for frame in frames_arr:
        dmat = compute_distance_matrix(frame)
        pair_dists = dmat[triu_i, triu_j]
        counts, _ = np.histogram(pair_dists, bins=edges)
        hist += 2.0 * counts  # count both i->j and j->i ordered pairs

    volume = float(box_volume) if box_volume is not None else (4.0 / 3.0) * np.pi * (r_max ** 3)
    number_density = n_atoms / volume
    shell_volumes = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    norm = n_frames * n_atoms * number_density * shell_volumes
    g_r = np.divide(hist, norm, out=np.zeros_like(hist), where=norm > 0)
    return bin_centers, g_r


def load_mdanalysis_frames(topology_path: str | Path, trajectory_path: str | Path) -> np.ndarray:
    """Load trajectory frames from PDB/DCD (or other MD formats) via MDAnalysis."""
    try:
        import MDAnalysis as mda
    except ImportError as exc:
        raise ImportError(
            "MDAnalysis is required to load binary trajectories (.dcd/.xtc). "
            "Install via `pip install MDAnalysis`."
        ) from exc

    universe = mda.Universe(str(topology_path), str(trajectory_path))
    coords = [ts.positions.copy() for ts in universe.trajectory]
    return np.stack(coords, axis=0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze MD trajectory RMSD and RDF.")
    parser.add_argument("--xyz-traj", type=Path, help="Multi-frame XYZ trajectory.")
    parser.add_argument("--pdb", type=Path, help="Topology PDB (for MDAnalysis DCD loading).")
    parser.add_argument("--dcd", type=Path, help="DCD trajectory (requires --pdb).")
    parser.add_argument("--rmsd", action="store_true", help="Compute frame-by-frame Kabsch RMSD.")
    parser.add_argument("--rdf", action="store_true", help="Compute all-atom RDF g(r).")
    parser.add_argument("--r-max", type=float, default=6.0, help="RDF cutoff radius (Angstrom).")
    parser.add_argument("--n-bins", type=int, default=60, help="Number of RDF histogram bins.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.xyz_traj:
        _, frames = read_xyz_trajectory(args.xyz_traj)
    elif args.pdb and args.dcd:
        frames = load_mdanalysis_frames(args.pdb, args.dcd)
    else:
        raise SystemExit("Provide either --xyz-traj or both --pdb and --dcd.")

    print(f"Loaded trajectory: {frames.shape[0]} frames, {frames.shape[1]} atoms")
    if args.rmsd:
        rmsds = compute_trajectory_rmsd(frames)
        print(
            f"RMSD (A) -> min: {rmsds.min():.4f}, mean: {rmsds.mean():.4f}, max: {rmsds.max():.4f}"
        )
    if args.rdf:
        r, g_r = compute_rdf(frames, r_max=args.r_max, n_bins=args.n_bins)
        peak_idx = int(np.argmax(g_r))
        print(f"RDF peak at r = {r[peak_idx]:.3f} A (g(r) = {g_r[peak_idx]:.3f})")


if __name__ == "__main__":
    main()
