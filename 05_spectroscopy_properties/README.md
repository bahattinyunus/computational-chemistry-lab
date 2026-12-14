# 05 — Spektroskopi ve Termokimyasal Özellikler (`05_spectroscopy_properties`)

Kuantum kimyası Hessian matrisi diyagonalizasyonu ile harmonik titreşim frekansları ($\text{cm}^{-1}$), sıfır noktası enerjisi (ZPE), entalpi ($H$), entropi ($S$), Gibbs serbest enerjisi ($\Delta G$) ve Lorentz genişletilmiş IR spektrum grafikleri üretir.

## Dosyalar

- `vibrational_thermochem.py`: PySCF harmonik frekans & termokimya çözücüsü ve saf NumPy/Matplotlib tabanlı Lorentzian IR spektrum çizicisi.

## Kullanım Örnekleri

```bash
# Su molekülü için 298.15 K'de harmonik frekans ve termokimya analizi
python 05_spectroscopy_properties/vibrational_thermochem.py \
  --xyz data/water.xyz \
  --xc b3lyp \
  --basis "6-31g(d)" \
  --temperature 298.15 \
  --ir-plot water_ir.png
```
