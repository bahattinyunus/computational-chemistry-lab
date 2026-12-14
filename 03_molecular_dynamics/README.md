# 03 — Moleküler Dinamik ve Yörünge Analizi (`03_molecular_dynamics`)

Klasik kuvvet alanları (**OpenMM** CUDA/CPU Langevin NVT), atomistik **ASE** dinamikleri ve yörünge analiz araçlarını (Kabsch RMSD ve Radyal Dağılım Fonksiyonu — RDF) içerir.

## Dosyalar

- `openmm_nvt_simulation.py`: PDB yapıları üzerinde OpenMM (AMBER14 / TIP3P) Langevin NVT simülasyonu ve `.dcd` / `.csv` çıktısı.
- `ase_md_runner.py`: ASE `Langevin` termostatı ile `.xyz` yapıları üzerinde MD simülasyonu (`emt`, `mace`, `xtb`).
- `trajectory_analysis.py`: Çok kareli `.xyz` yörünge okuyucu, Kabsch RMSD zaman serisi ve RDF hesaplayıcı (saf NumPy çekirdeği + opsiyonel `MDAnalysis` `.dcd` desteği).

## Kullanım Örnekleri

```bash
# Çok kareli bir .xyz yörüngesi üzerinde RMSD ve RDF analizi
python 03_molecular_dynamics/trajectory_analysis.py --xyz-traj trajectory.xyz --rmsd --rdf

# ASE ile Langevin NVT simülasyonu
python 03_molecular_dynamics/ase_md_runner.py --xyz data/ethanol.xyz --calculator mace --steps 500
```
