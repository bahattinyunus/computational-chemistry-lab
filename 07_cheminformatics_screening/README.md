# 07 — Kemoinformatik ve Sanal Tarama (`07_cheminformatics_screening`)

Kimyasal uzay keşfi, **Lipinski Beş Kuralı (Rule of Five)** fizikokimyasal tanımlayıcıları, **QED** ilaç benzerliği skoru ve **Morgan (ECFP4) parmak izleri** üzerinden ikili Tanimoto benzerliği hesaplamalarını içerir.

## Dosyalar

- `virtual_screening.py`: `.smi` dosyasından moleküler tanımlayıcı çıkarımı, Tanimoto benzerlik matrisi ve CSV raporlama.

## Kullanım Örnekleri

```bash
python 07_cheminformatics_screening/virtual_screening.py \
  --smi data/sample_molecules.smi \
  --out-csv screening_results.csv
```
