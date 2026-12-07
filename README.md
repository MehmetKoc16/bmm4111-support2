# BMM4111 · SUPPORT2

Bu dönem ödevi, SUPPORT2 verisi üzerinde hastane mortalitesi sınıflandırması, log maliyet regresyonu ve hasta kümelemesi için ortak bir temel kurar. Defter veri tanımayı, ortak özellik seçimini ve eğitim/test ön işlemesini gösterir.

**Veri atfı** · SUPPORT2, UCI Machine Learning Repository, veri kümesi 880, CC BY 4.0. [UCI veri kümesi ve lisans bilgisi](https://archive.ics.uci.edu/dataset/880/support2)

## Klasör yapısı

- `src/` veri yükleme, sütun grupları, bölme, ön işleme ve veri tanıma.
- `araclar/defter.py` defterin hücre kaynağı, JSON üreticisi ve yerel çalıştırıcısı.
- `odev.ipynb` Colab ve Jupyter için üretilmiş defter.
- `tests/` sentetik verilerle çalışan ağsız pytest testleri.
- `data/` yerel CSV önbelleği. `ciktilar/` yerelde üretilen figürler.

## Çalıştırma

**Colab** · `odev.ipynb` dosyasını açıp hücreleri sırayla çalıştırın. Kurulum hücresi depoyu klonlar. CSV ilk kullanımda UCI'den indirilir.

**Yerel (Python 3.12)** · Komutları depo kökünden çalıştırın. `data/support2.csv` varsa doğrudan okunur. Figürler `ciktilar/sekil_NN.png` olarak kaydedilir.

```sh
pip install -r requirements.txt
python araclar/defter.py calistir
python -m pytest -q
```

Hücreleri `araclar/defter.py` içinde düzenledikten sonra `python araclar/defter.py yaz` ile defteri yenileyin.

**Sınıflandırma** · En sık sınıf baseline'ı, ANN ve Random Forest için pozitif sınıf F1'i eğitimde beş katlı tabakalı CV ile ölçülür. Son değerlendirme `ciktilar/siniflandirma_sonuclar.csv` dosyasına yazılır.

**Regresyon** · `log1p(totcst)` hedefi için eğitim ortalaması baseline'ı, Ridge ve Random Forest, eğitimde beş katlı CV ile RMSE üzerinden değerlendirilir. Sonuçlar `ciktilar/regresyon_sonuclar.csv` dosyasına yazılır.

**Kümeleme** · Yaş, eşlik eden hastalık sayısı, günlük yaşam aktivitesi ve 3. gün fizyolojisini içeren 15 sayısal özellikle K-Means uygulanır. Ön işleme ve model yalnız eğitimde fit edilir. `k=2…8` için SSE dirseği incelenir ve varsayılan k en yüksek silüetle seçilir.

## Sızıntı önlemleri

- Ortak özellik kümesinden iki hedef, kimlik, olay sonrası alanlar, yatış sırasında oluşan şüpheli alanlar ve maliyet türevleri çıkarılır.
- Tüm görevler `hospdead` ile tabakalı ortak %80 eğitim / %20 test bölmesini kullanır. Regresyon, geçersiz maliyet kayıtlarını her parçada ayrı eler.
- Eksik sütun eleme, doldurma, ölçekleme ve kategori kodlama yalnızca eğitimde öğrenilir. Aynı dönüşümler teste uygulanır.

Ortak tohum `SEED = 42`.
