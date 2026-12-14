# 01 — Moleküler Temsil ve Konformer Üretimi (`01_molecular_representation`)

SMILES ve 2B moleküler grafiklerden 3B Öklid koordinatlarına geçiş, **ETKDGv3** konformer taraması, **MMFF94 / UFF** kuvvet alanı ön optimizasyonu ve iç koordinat (**Z-Matrix**) dönüşüm araçlarını içerir.

## Dosyalar

- `conformer_gen.py`: SMILES → 3B konformer üretimi (`.xyz`, `.sdf`) ve saf NumPy tabanlı Kartezyen → Z-Matrix dönüştürücüsü.

## Kullanım Örnekleri

```bash
# SMILES dizgesinden en düşük enerjili 3B konformer üret ve .xyz olarak kaydet
python 01_molecular_representation/conformer_gen.py \
  --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" \
  --num-confs 15 \
  --xyz-out data/caffeine_gen.xyz \
  --zmatrix

# Mevcut bir .xyz dosyasını Z-Matrix iç koordinatlarına çevir (RDKit gerektirmez)
python 01_molecular_representation/conformer_gen.py \
  --xyz-in data/water.xyz \
  --zmatrix
```
