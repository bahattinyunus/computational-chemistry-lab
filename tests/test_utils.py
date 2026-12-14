"""Automated tests for pure-Python/NumPy computational chemistry utilities and helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from utils.units import (
    BOHR_TO_ANGSTROM,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_MOL,
    angstrom_to_bohr,
    bohr_to_angstrom,
    convert_energy,
    ev_to_hartree,
    hartree_to_ev,
    hartree_to_kcal_mol,
    hartree_to_kj_mol,
    kcal_mol_to_hartree,
)
from utils.xyz_io import (
    compute_center_of_mass,
    compute_distance_matrix,
    compute_kabsch_rmsd,
    read_xyz,
    write_xyz,
    xyz_to_pyscf_atoms,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _load_module(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unit_conversions_roundtrip() -> None:
    assert hartree_to_ev(1.0) == pytest.approx(HARTREE_TO_EV)
    assert ev_to_hartree(hartree_to_ev(2.5)) == pytest.approx(2.5, rel=1e-12)
    assert hartree_to_kcal_mol(1.0) == pytest.approx(HARTREE_TO_KCAL_MOL)
    assert kcal_mol_to_hartree(hartree_to_kcal_mol(-76.4)) == pytest.approx(-76.4, rel=1e-12)
    assert hartree_to_kj_mol(1.0) > hartree_to_kcal_mol(1.0)
    assert bohr_to_angstrom(1.0) == pytest.approx(BOHR_TO_ANGSTROM)
    assert angstrom_to_bohr(bohr_to_angstrom(3.2)) == pytest.approx(3.2, rel=1e-12)


def test_convert_energy_matrix() -> None:
    val = convert_energy(1.0, "Hartree", "eV")
    assert val == pytest.approx(HARTREE_TO_EV)
    back = convert_energy(val, "ev", "HARTREE")
    assert back == pytest.approx(1.0, rel=1e-12)

    kcal = convert_energy(1.0, "hartree", "kcal/mol")
    assert kcal == pytest.approx(HARTREE_TO_KCAL_MOL)

    with pytest.raises(ValueError, match="Unsupported"):
        convert_energy(1.0, "hartree", "joule")
    with pytest.raises(ValueError, match="Unsupported"):
        convert_energy(1.0, "erg", "ev")


@pytest.mark.parametrize(
    ("filename", "expected_atoms"),
    [
        ("water.xyz", 3),
        ("methane.xyz", 5),
        ("ethanol.xyz", 9),
        ("benzene.xyz", 12),
        ("caffeine.xyz", 24),
    ],
)
def test_data_xyz_files_valid(filename: str, expected_atoms: int) -> None:
    mol = read_xyz(DATA_DIR / filename)
    assert mol.num_atoms == expected_atoms
    dmat = compute_distance_matrix(mol.coords)
    assert dmat.shape == (expected_atoms, expected_atoms)
    assert np.allclose(dmat, dmat.T)
    assert np.allclose(np.diag(dmat), 0.0)
    # No overlapping atoms
    off_diag = dmat[np.triu_indices(expected_atoms, k=1)]
    assert np.all(off_diag > 0.8)


def test_water_and_benzene_bond_lengths() -> None:
    water = read_xyz(DATA_DIR / "water.xyz")
    w_dmat = compute_distance_matrix(water.coords)
    # O-H bond length ~ 0.957 A
    assert w_dmat[0, 1] == pytest.approx(0.957, abs=0.02)
    assert w_dmat[0, 2] == pytest.approx(0.957, abs=0.02)

    benzene = read_xyz(DATA_DIR / "benzene.xyz")
    b_dmat = compute_distance_matrix(benzene.coords)
    # Adjacent C-C bond length = 1.397 A
    assert b_dmat[0, 1] == pytest.approx(1.397, abs=0.01)


def test_xyz_write_read_roundtrip_and_pyscf_format(tmp_path: Path) -> None:
    water = read_xyz(DATA_DIR / "water.xyz")
    out_file = tmp_path / "water_copy.xyz"
    write_xyz(out_file, water.symbols, water.coords, comment="Roundtrip test")
    loaded = read_xyz(out_file)
    assert loaded.symbols == water.symbols
    assert np.allclose(loaded.coords, water.coords, atol=1e-7)

    pyscf_str = xyz_to_pyscf_atoms(water.symbols, water.coords)
    lines = pyscf_str.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("O ")

    com = compute_center_of_mass(water.symbols, water.coords)
    assert com.shape == (3,)
    # Symmetric water molecule in yz plane -> COM x == 0, y == 0
    assert com[0] == pytest.approx(0.0, abs=1e-8)
    assert com[1] == pytest.approx(0.0, abs=1e-8)


def test_kabsch_rmsd_rigid_transform_and_perturbation() -> None:
    caffeine = read_xyz(DATA_DIR / "caffeine.xyz")
    coords = caffeine.coords

    # Build arbitrary 3D rotation matrix via QR
    rng = np.random.default_rng(12345)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0

    transformed = coords @ q_mat + np.array([12.5, -4.2, 7.1])
    rmsd_exact = compute_kabsch_rmsd(transformed, coords)
    assert rmsd_exact == pytest.approx(0.0, abs=1e-10)

    perturbed = coords.copy()
    perturbed[0, 0] += 0.5
    assert compute_kabsch_rmsd(perturbed, coords) > 0.05


def test_cartesian_to_zmatrix() -> None:
    conformer_mod = _load_module("01_molecular_representation/conformer_gen.py", "conformer_gen")

    water = read_xyz(DATA_DIR / "water.xyz")
    zmat_water = conformer_mod.cartesian_to_zmatrix(water.symbols, water.coords)
    lines = zmat_water.splitlines()
    assert len(lines) == 3
    assert lines[0].strip() == "O"
    # Third line contains H-O-H angle (~104.5 degrees)
    tokens = lines[2].split()
    assert float(tokens[2]) == pytest.approx(0.957, abs=0.02)
    assert float(tokens[4]) == pytest.approx(104.5, abs=0.5)

    ethanol = read_xyz(DATA_DIR / "ethanol.xyz")
    zmat_ethanol = conformer_mod.cartesian_to_zmatrix(ethanol.symbols, ethanol.coords)
    assert len(zmat_ethanol.splitlines()) == 9


def test_trajectory_analysis_rmsd_and_rdf(tmp_path: Path) -> None:
    traj_mod = _load_module("03_molecular_dynamics/trajectory_analysis.py", "trajectory_analysis")
    water = read_xyz(DATA_DIR / "water.xyz")

    traj_file = tmp_path / "water_traj.xyz"
    chunks: list[str] = []
    for step in range(4):
        shifted = water.coords + np.array([step * 0.5, 0.0, 0.0])
        if step == 3:
            shifted[1, 1] += 0.2  # distort final frame
        chunks.append(f"{water.num_atoms}\nFrame {step}")
        for sym, (x, y, z) in zip(water.symbols, shifted):
            chunks.append(f"{sym} {x:.6f} {y:.6f} {z:.6f}")
    traj_file.write_text("\n".join(chunks) + "\n", encoding="utf-8")

    symbols, frames = traj_mod.read_xyz_trajectory(traj_file)
    assert symbols == water.symbols
    assert frames.shape == (4, 3, 3)

    rmsds = traj_mod.compute_trajectory_rmsd(frames, ref_frame_idx=0)
    assert rmsds[0] == pytest.approx(0.0, abs=1e-10)
    assert rmsds[1] == pytest.approx(0.0, abs=1e-10)
    assert rmsds[3] > 0.05

    r, g_r = traj_mod.compute_rdf(frames, r_max=4.0, n_bins=40)
    assert r.shape == (40,)
    assert g_r.shape == (40,)
    assert np.all(g_r >= 0.0)
    assert np.max(g_r) > 0.0


def test_lorentzian_broadening_and_ir_plot(tmp_path: Path) -> None:
    spec_mod = _load_module(
        "05_spectroscopy_properties/vibrational_thermochem.py",
        "vibrational_thermochem",
    )
    freqs = [1600.0, 3650.0]
    intensities = [0.5, 1.0]
    grid, spectrum = spec_mod.lorentzian_broadening(freqs, intensities, fwhm=20.0)

    assert grid.shape == spectrum.shape
    assert np.all(spectrum > 0.0)
    peak_wavenumber = grid[int(np.argmax(spectrum))]
    assert peak_wavenumber == pytest.approx(3650.0, abs=5.0)

    png_path = tmp_path / "ir_test.png"
    out = spec_mod.plot_ir_spectrum(freqs, intensities, png_path)
    assert out.exists()
    assert out.stat().st_size > 1000
