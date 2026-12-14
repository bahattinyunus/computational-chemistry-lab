# 04 — Makine Öğrenmesi Potansiyelleri (`04_ml_potentials`)

DFT doğruluğundaki enerji ve atomik kuvvet tahminlerini $O(N)$ ölçeklenebilirlikle sunan **TorchANI (ANI-2x)** ve **MACE (MACE-MP-0 / MACE-OFF)** nöral ağ potansiyellerini içerir.

## Dosyalar

- `torchani_eval.py`: ANI-2x ile tek nokta enerji ve atomik kuvvet vektörleri (CPU/CUDA).
- `mace_eval.py`: MACE-MP / MACE-OFF temel modelleriyle tek nokta değerlendirme ve opsiyonel BFGS geometri optimizasyonu.

## Kullanım Örnekleri

```bash
# ANI-2x ile Kafein enerjisi ve maksimum kuvvet normu
python 04_ml_potentials/torchani_eval.py --xyz data/caffeine.xyz

# MACE-MP ile enerji ve BFGS geometri optimizasyonu
python 04_ml_potentials/mace_eval.py --xyz data/ethanol.xyz --optimize --out data/ethanol_mace_opt.xyz
```
