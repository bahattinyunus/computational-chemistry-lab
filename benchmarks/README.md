# Benchmarks (`benchmarks`)

Aynı molekül kümesi üzerinde klasik CPU DFT (**PySCF**), CUDA hızlandırmalı DFT (**gpu4pyscf**) ve makine öğrenmesi potansiyellerinin (**TorchANI**, **MACE**) çalışma süresi (ms) ve toplam enerji değerlerini kıyaslar.

## Dosyalar

- `mace_vs_dft_benchmark.py`: Sistemde kurulu motorları otomatik algılayıp `data/*.xyz` dosyaları üzerinde zamanlama ve enerji kıyaslaması yapan betik.

## Kullanım Örnekleri

```bash
python benchmarks/mace_vs_dft_benchmark.py --data-dir data --out-json benchmark_results.json
```
