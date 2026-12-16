# BMM4111 Dönem Ödevi · SUPPORT2

Bu depo SUPPORT2 verisi üzerinde hastane mortalitesi sınıflandırması, yatış maliyeti regresyonu, K-Means kümelemesi, sızıntı deneyi ve ek deneyleri içeren dönem ödevini barındırır.

## Veri

SUPPORT2, UCI Machine Learning Repository veri kümesi 880, CC BY 4.0 lisanslıdır. Veri kümesi 9.105 satır × 48 sütundan oluşur. [UCI SUPPORT2 veri kümesi](https://archive.ics.uci.edu/dataset/880/support2)

## Colab

[Defteri Colab'da aç](https://colab.research.google.com/github/MehmetKoc16/bmm4111-support2/blob/main/odev.ipynb). Defterin tamamı 2 çekirdekte yerelde yaklaşık 12–15 dakika, Colab'da yaklaşık 20 dakika sürer.

Colab'da çalıştırma:
1. Çalışma zamanı > Tümünü çalıştır. Kurulum hücresi depoyu klonlar ve sabit paket sürümlerini kurar. Colab numpy'yi önceden yüklediği için ilk çalıştırmada bu hücre "Oturumu yeniden başlat" hatasıyla durur.
2. Çalışma zamanı > Oturumu yeniden başlat ve tümünü çalıştır. Kurulan sürümler yüklenir ve defter baştan sona çalışır.

## Klasör yapısı

- `src/veri.py` — Veri yükleme, sütun grupları ve temizlik.
- `src/bolme.py` — Ortak eğitim/test bölmesi.
- `src/on_isleme.py` — Eksik sütun eleme, doldurma, ölçekleme ve kategori kodlama.
- `src/veri_tanima.py` — Veri tanıma tabloları ve grafikleri.
- `src/siniflandirma.py` — Sınıflandırma modelleri, CV ve ölçütler.
- `src/regresyon.py` — Regresyon modelleri, CV ve ölçütler.
- `src/kumeleme.py` — K-Means ön işleme, tarama ve profil işlemleri.
- `src/sizinti.py` — Sızıntı senaryoları ve karşılaştırmaları.
- `src/ek_deneyler.py` — Eksiklik göstergesi, sosyal sütun ve bölme duyarlılığı ek deneyleri.
- `araclar/defter.py` — Defter hücre kaynağı, üreticisi ve yerel çalıştırıcısı.
- `odev.ipynb` — Colab ve Jupyter defteri; yerel çalıştırmanın tablo ve grafikleri içinde kayıtlıdır.
- `tests/` — Sentetik verilerle çalışan ağsız pytest testleri.
- `data/` ve `ciktilar/` — Gitignore'da; yerelde veri önbelleği ve çıktılar oluşur.

## Çalıştırma

**Colab:** `odev.ipynb` dosyasını açıp hücreleri sırayla çalıştırın. Kurulum hücresi depoyu klonlayıp gerekli paketleri kurar; veri ilk kullanımda UCI'den indirilir.

**Yerel (Python 3.12):** Depo kökünde çalıştırın.

```sh
pip install -r requirements.txt
python araclar/defter.py calistir
python -m pytest -q
```

Hücre kaynağını düzenledikten sonra defteri `python araclar/defter.py yaz` komutuyla üretin. Bu komut kayıtlı çıktıları siler; defteri Jupyter'de baştan sona çalıştırıp yeniden kaydedin.

## Defter bölümleri

| Bölüm | Konu | İçerik |
|---|---|---|
| 1 | Kurulum | Colab depo ve paket kurulumu; yerel yol ayarı |
| 2 | Veri yükleme ve ilk bakış | Veri boyutu, türleri ve ilk satırlar |
| 3 | Veri tanıma | Eksikler, aykırılar, maliyet ve tutarlılık |
| 4 | Görevler ve ortak özellikler | Hedefler, sütun grupları ve ortak X |
| 5 | Ortak bölme ve ön işleme | Tabakalı bölme ve eğitimde öğrenilen dönüşümler |
| 6 | Sınıflandırma | CV, ANN ve Random Forest seçimi, test ölçütleri ve eşik ayarı |
| 7 | Regresyon | CV, modeller, test ölçütleri ve maliyet dönüşümü |
| 8 | Kümeleme | Ön işleme, k taraması, K-Means profilleri ve ölçütler |
| 9 | Sızıntı deneyi | Sızıntı sütunları, ön işleme ve özellik seçimi karşılaştırmaları |
| 10 | Ek deneyler | Eksiklik göstergesi; eğitim yılı, gelir ve ırk sütunlarının katkısı; 12 farklı bölmede test sonucu |

## Deney tasarımı

Tüm görevlerde `SEED = 42` ile `hospdead`'e göre tabakalı ortak %80/%20 bölme kullanılır. Ön işleme adımları `Pipeline` içinde yalnızca eğitim verisinde fit edilir. Model seçimi yalnızca eğitimde 5 katlı CV ile yapılır: sınıflandırmada `StratifiedKFold` ve F1, regresyonda `KFold` ve RMSE kullanılır. Tahmin anı çalışmaya alınmanın 3. günüdür. Model, ayar ve eşik seçiminde test kümesi kullanılmaz; test skorları bölüm 6.5–6.8, 7.5–7.9, 8.8 ve 9'da yalnız gösterim içindir. Bölüm 9.5'in "yanlış" kolu sızıntıyı göstermek için ön işlemeyi bilerek eğitim + test üzerinde öğrenir. En fazla 2 çekirdek kullanılır.

### Ortak X'ten çıkarılan sütunlar

| Grup | Sütunlar | Gerekçe |
|---|---|---|
| Kimlik | `id` | Kayıt tanımlayıcısı |
| Olay sonrası | `death`, `d.time`, `slos`, `sfdm2` | Olay veya izlem sonrası bilgiler |
| Yatış sırasında oluşan | `avtisst`, `dnr`, `dnrday` | Yatış sürecinde oluşur; `dnrday`, DNR kararı olmayan 5.880 satırın hepsinde `slos` değerine eşittir |
| Maliyet türevleri | `totmcst`, `charges` | Maliyetle ilişkili türetilmiş ölçüler |
| Hedefler | `hospdead`, `totcst` | Hedef sütunlar birbirinin X'ine girmez |

%40'tan fazla eksik olan `glucose`, `bun`, `urine` ve `adlp` sütunları `Pipeline` içinde atılır.

## Sonuç özeti

### Sınıflandırma (test, pozitif sınıf = hastanede ölüm)

| Model | CV F1 | Test F1 | Test ROC AUC | Test Recall | Test Specificity |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,000 | 0,000 | 0,500 | 0,000 | 1,000 |
| ANN (64,32), alpha 1e-4 | 0,644 | 0,642 | 0,893 | 0,566 | 0,931 |
| Random Forest (balanced, depth 10, leaf 5) | 0,665 | 0,714 | 0,902 | 0,782 | 0,858 |

Eşik ayarı (yalnız eğitim CV): ANN eşik 0,331 → test F1 0,682; RF eşik 0,49 → 0,721.

### Regresyon (test, `log1p(totcst)`)

| Model | CV RMSE | Test RMSE | Test R² | Test MAE ($) |
|---|---:|---:|---:|---:|
| Baseline | 1,200 | 1,160 | 0,000 | 22.570 |
| Ridge (alpha 1) | 0,836 | 0,822 | 0,498 | 19.760 |
| Random Forest (max_features 0,33, leaf 5) | 0,777 | 0,758 | 0,573 | 16.077 |

### Kümeleme

K-Means k=2 (silüet 0,103; rastgele permütasyon maks 0,058; belirgin dirsek yok); kümelerde hastanede ölüm oranı %19 ve %36 (eğitim).

### Sızıntı deneyi

Sabit RF, test: sınıflandırma F1 0,714 → süreç içi ve olay sonrası sütunlarıyla 0,926 (AUC 0,902 → 0,992); regresyon R² 0,573 → maliyet türevleriyle 0,956. Ön işleme tüm veride fit: 5 tohumda fark F1 −0,0007 ± 0,0008. Saf gürültüde özellik seçimi CV'den önce AUC 0,571, `Pipeline` içinde 0,481.

## Testler ve tekrarlanabilirlik

`tests/` içindeki 10 `test_*.py` dosyası sentetik veriyle, ağsız çalışır. `SEED = 42`; aynı tohumla aynı sonuç testlerde denetlenir. Sonuçlar numpy 2.4.0, scipy 1.17.0, pandas 2.3.3 ve scikit-learn 1.8.0 ile üretildi; bu sürümler `requirements.txt`'te sabitlendi. Başka sürümlerde Random Forest skorları küçük farklarla değişebilir. Aynı sabit sürümlerle Colab'da (Linux, Python 3.13) sınıflandırma, Ridge ve kümeleme sonuçları birebir aynıdır. Regresyon Random Forest araması orada `min_samples_leaf=1` seçer: CV RMSE 0,7766 ± 0,0138, eğitim R² 0,943, test R² 0,572. Yerelde (Windows, Python 3.12) `min_samples_leaf=5` seçilir: CV RMSE 0,7771 ± 0,0140, eğitim R² 0,814, test R² 0,573. İki ayarın CV RMSE farkı 0,0005'tir ve katlar arası standart sapmanın (0,014) altındadır. Colab'da kurulum hücresi sürüm farkı görürse durur: Çalışma zamanı > Oturumu yeniden başlat, sonra hücreleri baştan çalıştırın.
