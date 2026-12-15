# xai-from-scratch

Açıklanabilir yapay zekâ (XAI) yöntemlerinin yalnızca NumPy ile sıfırdan yazılmış uygulamaları. Amaç, `shap` ya da `lime` paketlerini kara kutu olarak çağırmak yerine her yöntemin ne hesapladığını açıkça görmek ve matematiksel özelliklerini testlerle doğrulamak.

![Rastgele ormanda SHAP ve LIME karşılaştırması; ICE eğrileri ve PDP](docs/shap_lime_ice.png)

Solda aynı tahmin için kesin SHAP ve LIME atıfları: rastgele ormanda iki yöntemin sıralaması neredeyse hiç örtüşmüyor. Sağda, eğimi başka bir özelliğe göre işaret değiştiren bir modelde PDP neredeyse düz çıkarken ICE eğrileri asıl etkiyi gösteriyor. Yeniden üretmek için: `python examples/plot_figures.py`.

## Yöntemler

| Yöntem | Fonksiyon | Ne açıklar |
|---|---|---|
| Kesin Shapley değerleri | `exact_shapley` | Tek bir tahmini, tüm 2^d koalisyonu sayarak özelliklere paylaştırır |
| Kernel SHAP | `kernel_shap` | Aynı değerleri ağırlıklı en küçük kareler ile yaklaşık hesaplar (Lundberg & Lee, 2017) |
| LIME (tablo verisi) | `lime_tabular` | Tahminin çevresine yerel, ağırlıklı doğrusal bir vekil model oturtur (Ribeiro vd., 2016) |
| Permütasyon önemi | `permutation_importance` | Bir sütun karıştırılınca skorun ne kadar düştüğünü ölçer (Breiman, 2001) |
| Kısmi bağımlılık ve ICE | `partial_dependence`, `ice_curves` | Bir özellik değişince tahminin ortalamada ve tek tek örneklerde nasıl değiştiğini gösterir |
| Integrated Gradients | `integrated_gradients` | Gradyanı bir referans noktasından girdiye kadar integre eder (Sundararajan vd., 2017) |
| Açıklama kararlılığı | `attribution_stability` | Girdiye küçük gürültü eklenince açıklamanın ne kadar değiştiğini ölçer |

Shapley fonksiyonları müdahaleci (interventional) değer fonksiyonunu kullanır: koalisyondaki özellikler `x`'ten, diğerleri arka plan örneklerinden gelir.

## Testler neyi doğruluyor

Testler sonuçların bir kütüphaneyle aynı çıkmasına değil, yöntemlerin teorik özelliklerine dayanır:

- **Verimlilik (efficiency):** Shapley değerlerinin toplamı `f(x) − E[f(arka plan)]` değerine eşit.
- **Doğrusal model kapalı formu:** Doğrusal modelde `φ_i = w_i (x_i − E[x_i])`.
- **Kukla ve simetri:** Modelin kullanmadığı özellik 0 alır, birbirinin yerine geçebilen iki özellik eşit pay alır.
- **Kernel SHAP:** Tüm koalisyonlar sayıldığında kesin Shapley değerleriyle aynı, örneklemeyle yakın ve verimliliği koruyor.
- **LIME:** Doğrusal modelde eğimleri birebir buluyor; doğrusal olmayan modelde yerel gradyana yaklaşıyor.
- **Integrated Gradients bütünlüğü (completeness):** Atıfların toplamı `F(x) − F(referans)`.
- **ICE:** Eğimi örneğe göre işaret değiştiren bir modelde PDP düz çıkarken ICE eğrileri farkı gösteriyor.

```bash
pip install -e ".[dev]"
pytest -q
```

## Örnek: yöntemler ne zaman ayrışıyor

`examples/explain_breast_cancer.py`, meme kanseri veri setinden 8 özellikle tek bir tahmini tüm yöntemlerle açıklar.

**Lojistik regresyon (log-odds):** Model doğrusal olduğu için kesin SHAP, Kernel SHAP, LIME ve Integrated Gradients aynı atıfları verir. Bu, uygulamaların birbiriyle tutarlı olduğunun kontrolüdür.

**Rastgele orman (P(iyi huylu)):** Burada yöntemler ayrışır:

| Ölçüm | Değer |
|---|---|
| Kesin SHAP ile LIME arasındaki sıra uyumu (Spearman) | 0.02 |
| LIME vekil modelinin yerel uyumu (ağırlıklı R²) | 0.40 |
| Kesin SHAP'ın 0.1 standart sapmalık gürültüye karşı sıra kararlılığı | 0.98 |

Ağaç tabanlı modelin karar yüzeyi basamaklı olduğu için doğrusal bir vekil onu iyi temsil edemez ve LIME'ın sıralaması SHAP'la neredeyse hiç örtüşmez. Bir açıklamaya güvenmeden önce vekilin uyumuna ve açıklamanın kararlılığına bakmak bu yüzden önemlidir.

```bash
python examples/explain_breast_cancer.py
```

## Yapı

```
xaiscratch/
  shapley.py               kesin Shapley ve Kernel SHAP
  lime.py                  LIME (tablo verisi)
  permutation.py           permütasyon önemi
  partial_dependence.py    PDP ve ICE
  integrated_gradients.py  Integrated Gradients
  stability.py             Spearman, top-k Jaccard, kararlılık
tests/                     özellik tabanlı testler
examples/                  meme kanseri örneği
```

## Sınırlar

- `exact_shapley` 2^d model çağrısı yapar; yaklaşık 15 özelliğin üstünde `kernel_shap` kullanın.
- Müdahaleci değer fonksiyonu özellikleri bağımsız varsayar; güçlü korelasyonda gerçekçi olmayan noktalar üretebilir.
- LIME yalnızca sürekli özellikler içindir; kategorik değişkenler için ayrı bir örnekleme gerekir.
