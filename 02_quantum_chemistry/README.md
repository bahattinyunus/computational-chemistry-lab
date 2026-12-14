# 02 — Kuantum Kimyası ve Elektronik Yapı (`02_quantum_chemistry`)

PySCF ve `gpu4pyscf` kullanarak *ab initio* Hartree-Fock (RHF/UHF) ve Yoğunluk Fonksiyoneli Teorisi (DFT: B3LYP, PBE0, wB97X-D) hesaplamaları, `geomeTRIC` tabanlı geometri optimizasyonu ve uçtan uca SMILES → DFT boru hattı betiklerini içerir.

## Dosyalar

- `dft_single_point.py`: Tek nokta enerji, HOMO-LUMO boşluğu, dipol momenti ve Mulliken yük analizi.
- `dft_optimizer.py`: `geomeTRIC` çözücüsü ile iç koordinatlarda DFT geometri optimizasyonu.
- `smiles_to_dft_pipeline.py`: SMILES → RDKit ETKDGv3/MMFF94 → PySCF B3LYP/6-31G(d) tam iş akışı.

## Kullanım Örnekleri

```bash
# Su molekülü için tek nokta B3LYP/6-31G(d) hesaplaması
python 02_quantum_chemistry/dft_single_point.py --xyz data/water.xyz --method rks --xc b3lyp --basis "6-31g(d)"

# Geometri optimizasyonu
python 02_quantum_chemistry/dft_optimizer.py --xyz data/water.xyz --out data/water_opt.xyz

# Uçtan uca SMILES -> DFT boru hattı (varsayılan: Kafein)
python 02_quantum_chemistry/smiles_to_dft_pipeline.py
```
