# 06 — Reaksiyon Yolları ve Geçiş Durumu (`06_reaction_pathways`)

**ASE** tabanlı Climbing-Image **NEB (Nudged Elastic Band)** yöntemiyle tepken (reactant) ve ürün (product) geometrileri arasındaki minimum enerji yolunu (MEP) ve aktivasyon bariyerini ($E_a$) hesaplar.

## Dosyalar

- `neb_reaction_path.py`: Çoklu ara görüntü (image) enterpolasyonu, Climbing-Image NEB optimizasyonu, ileri/geri aktivasyon bariyeri raporu ve reaksiyon profili grafiği.

## Kullanım Örnekleri

```bash
python 06_reaction_pathways/neb_reaction_path.py \
  --reactant reactant.xyz \
  --product product.xyz \
  --images 7 \
  --calculator mace \
  --plot reaction_profile.png
```
