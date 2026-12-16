"""Ödev defterinin tek kaynağı ve yerel çalıştırıcısı."""

import argparse
import json
import os
import sys
import traceback
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter

DEPO_KOKU = Path(__file__).resolve().parents[1]

HUCRELER = [
    ("md", """# BMM4111 Dönem Ödevi · SUPPORT2

Aynı SUPPORT2 verisiyle hastanede ölüm (`hospdead`) sınıflandırması, `log1p(totcst)` regresyonu, K-Means kümelemesi, sızıntı deneyi ve ek deneyler yapılır. Bölümler: 1. Kurulum; 2. Veri yükleme ve ilk bakış; 3. Veri tanıma; 4. Görevler ve ortak özellikler; 5. Ortak bölme ve ön işleme; 6. Sınıflandırma; 7. Regresyon; 8. Kümeleme; 9. Sızıntı deneyi; 10. Ek deneyler."""),
    ("md", """## 1. Kurulum

Colab'da depo klonlanır ve sabit paket sürümleri kurulur. Colab numpy'yi önceden yüklediği için ilk çalıştırmada hücre durur: Çalışma zamanı > Oturumu yeniden başlat ve tümünü çalıştır. Yerelde defter depo kökünden açılır."""),
    ("code", """import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/MehmetKoc16/bmm4111-support2"
depo_koku = Path.cwd()
if "google.colab" in sys.modules:
    depo_koku = Path("/content") / "bmm4111-support2"
    if depo_koku.is_dir():
        subprocess.run(["git", "-C", str(depo_koku), "pull", "--ff-only"], check=False)
    else:
        subprocess.run(["git", "clone", REPO_URL, str(depo_koku)], check=True)
    os.chdir(depo_koku)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

import numpy
import pandas
import scipy
import sklearn

# Sonuçlar bu sürümlerle üretildi; Random Forest gibi modeller başka sürümlerde küçük farklarla değişebilir.
SABIT_SURUMLER = {"numpy": "2.4.0", "scipy": "1.17.0", "pandas": "2.3.3", "scikit-learn": "1.8.0"}
yuklu_surumler = {"numpy": numpy.__version__, "scipy": scipy.__version__,
                  "pandas": pandas.__version__, "scikit-learn": sklearn.__version__}
print("Paket sürümleri:", yuklu_surumler)
farkli = {ad: s for ad, s in yuklu_surumler.items() if s != SABIT_SURUMLER[ad]}
if farkli:
    mesaj = (f"Sabit sürümlerden farklı paketler: {farkli}. "
             "Çalışma zamanı > Oturumu yeniden başlat, sonra hücreleri baştan çalıştırın.")
    if "google.colab" in sys.modules:
        raise RuntimeError(mesaj)
    print("Uyarı:", mesaj)

if str(depo_koku) not in sys.path:
    sys.path.insert(0, str(depo_koku))

try:
    display
except NameError:
    display = print"""),
    ("md", """## 2. Veri yükleme ve ilk bakış

`veri_yukle` yerel CSV'yi okur veya UCI'den indirir. Boyut, tür dağılımı ve ilk beş satır gösterilir."""),
    ("code", """from src.veri import veri_yukle

df = veri_yukle()
print(f"Veri boyutu: {df.shape[0]} satır × {df.shape[1]} sütun")
display(df.dtypes.astype(str).value_counts().rename("sütun_adedi"))
display(df.head())"""),
    ("md", """## 3. Veri tanıma

`eksik_tablo` ve `eksik_orani_grafigi` tüm veriyi betimler. Sütun eleme kararı eğitim parçasıyla verilir."""),
    ("code", """from src.veri_tanima import (
    aykiri_ozet,
    eksik_orani_grafigi,
    eksik_tablo,
    kutu_grafigi,
    maliyet_histogrami,
    sinif_dagilimi,
    sinif_dagilimi_grafigi,
    tutarsizlik_kontrolleri,
)

display(eksik_tablo(df))
eksik_fig = eksik_orani_grafigi(df)"""),
    ("md", """`aykiri_ozet` ve `kutu_grafigi` 1,5 × IQR kuralını kullanır. Tablo, var/yok sütunları (`diabetes`, `dementia`) dışındaki tüm sayısal özellikleri ve `totcst` sütununu kapsar; grafik altı örnek sütunu gösterir. Aykırı oranının paydası ilgili sütunun dolu kayıtlarıdır. Aykırı değerler silinmez. `tutarsizlik_kontrolleri` id dışındaki tüm sütunları aynı olan yinelenen kayıtları, maliyet ve fizyoloji kontrollerini, kategori değerlerini ve adetlerini raporlar. Bu adımlar yalnızca betimleyicidir."""),
    ("code", """from src.veri import ozellik_sutunlari, tur_ayir

# Var/yok sütunlarında (0/1) IQR anlamsızdır: az görülen değerin tamamı aykırı sayılır.
sayisal_adaylar, _ = tur_ayir(df, ozellik_sutunlari(df))
incelenen_sutunlar = [s for s in sayisal_adaylar if df[s].nunique() > 2] + ["totcst"]
display(aykiri_ozet(df, incelenen_sutunlar).sort_values("oran", ascending=False, ignore_index=True))
kutu_fig = kutu_grafigi(df, ["age", "meanbp", "hrt", "bili", "crea", "totcst"])
display(tutarsizlik_kontrolleri(df))"""),
    ("md", """`temizle`, `meanbp ≤ 0` değerlerini eksik kabul eder. Yaşayan bir hastanın ortalama tansiyonu 0 olamaz ve sıfır eksik değer kodu olabilir. Kural her satıra sabit uygulanır ve veriden öğrenilmediği için bölmeden önce uygulanabilir. `hrt ≤ 0` ve `resp ≤ 0` kayıtları yukarıdaki tabloda yalnız raporlanır; değerleri değiştirilmez."""),
    ("code", """from src.veri import temizle

df, degisen_meanbp = temizle(df)
print(f"Eksik olarak işaretlenen meanbp değeri: {degisen_meanbp}")"""),
    ("md", """`sinif_dagilimi` ve `sinif_dagilimi_grafigi` hastane mortalitesini özetler. `maliyet_histogrami` ham maliyet için dolu kayıtları, log hedef için pozitif kayıtları kullanır."""),
    ("code", """display(sinif_dagilimi(df))
sinif_fig = sinif_dagilimi_grafigi(df)
maliyet_fig = maliyet_histogrami(df)"""),
    ("md", """## 4. Görevler ve ortak özellikler

- **Tahmin anı** çalışmaya alınmanın 3. günüdür. Fizyolojik ölçümler, `sps`/`aps` skorları ve `surv2m`/`surv6m`/`prg2m`/`prg6m` tahminleri bu güne aittir; X yalnız bu anda bilinen alanları içerir.
- **Hedefler** `hospdead` sınıflandırma, `log1p(totcst)` regresyon hedefidir. Kümeleme etiketsizdir. Ödev kuralı gereği `hospdead` ve `totcst` tüm görevlerin özelliklerinden çıkarılır. Regresyonda `regresyon_hedefi` her bölmede ayrı uygulanır ve yalnızca pozitif maliyetli satırları seçer.
- **Kimlik** `id` kayıt tanımlayıcısıdır.
- **Olay sonrası** `death`, `d.time`, `slos`, `sfdm2` ölüm, takip süresi, yatış süresi ve ikinci ay işlevselliği gibi sonradan öğrenilen bilgileri içerir.
- **Süreç içi şüpheli** `avtisst` 3–25. günlerin TISS ortalamasıdır; `dnr` ve `dnrday` yatış boyunca oluşur. Bu alanlar 3. günde bilinmez.
- **Maliyet türevleri** `totmcst` ve `charges` maliyetin başka ölçümleridir ve `totcst` ile sırasıyla r=0,95 ve r=0,87 korelasyon gösterir.

`ozellik_sutunlari` sınıflandırma ve regresyon için ortak 36 sütunu oluşturur; kümeleme bunların 15 sayısal sütunluk alt kümesini kullanır (bölüm 8). `sizintili_ozellik_sutunlari` deney için yalnızca olay sonrası ve şüpheli süreç sütunlarını ekler."""),
    ("code", """from src.veri import ozellik_sutunlari, tur_ayir

ozellikler = ozellik_sutunlari(df)
print(f"Ortak özellik sayısı: {len(ozellikler)}")"""),
    ("md", """## 5. Ortak bölme ve ön işleme

`bol` %80 eğitim ve %20 test bölmesini `hospdead` ile tabakalı ve `SEED = 42` ile tekrarlanabilir biçimde kurar. `on_isleyici` yalnız eğitimde fit edilir. `%40` eşiğini aşan sütunları `EksikSutunAtici` seçer. Doldurma, ölçekleme ve kategori kodlama da eğitimde öğrenilir."""),
    ("code", """from src.bolme import bol
from src.on_isleme import on_isleyici
from src.veri import SINIF_HEDEF

train_idx, test_idx = bol(df)
train = df.loc[train_idx]
print(f"Eğitim: {len(train_idx)} satır, hospdead=1 oranı %{100 * train[SINIF_HEDEF].mean():.2f}")
print(f"Test: {len(test_idx)} satır")

sayisal, kategorik = tur_ayir(train, ozellikler)
on_isleme = on_isleyici(sayisal, kategorik)
X_train_ornek = on_isleme.fit_transform(train[ozellikler])
atici = on_isleme.named_steps["eksik_sutun_atici"]
print("Eğitimde %40'tan fazla eksik olduğu için atılan sütunlar:", atici.atilan_sutunlar_)
print(f"Ön işleme örneğinde eğitim boyutu: {X_train_ornek.shape}")"""),
    ("md", """## 6. Sınıflandırma

### 6.1. Problem ve ölçüt

Bir gözlem bir hasta yatışıdır. X, 36 ortak özelliği içerir. y, iki kategori belirten `hospdead` etiketidir (0 yaşadı, 1 hastanede öldü).

Birincil ölçüt pozitif sınıfın (`hospdead=1`) F1 skorudur. Sınıflar yaklaşık %74/%26 oranındadır. Her yatış için “yaşadı” tahmini yaklaşık %74 accuracy verir ve hiçbir ölümü yakalayamaz. Ayrıca macro F1 raporlanır."""),
    ("md", """### 6.2. Çapraz doğrulama

Eğitim kümesi `StratifiedKFold` ile beş tabakalı kata ayrılır (`shuffle=True`, `random_state=42`). ANN ve Random Forest ön işlemeyi her katın eğitim parçasında `Pipeline` içinde öğrenir. ANN erken durdurma için kendi eğitim parçasının %10'unu iç doğrulamaya ayırır. CV F1, katın dış doğrulama parçasında ölçülür."""),
    ("md", """### 6.3. Model ve ayar seçimi

`GridSearchCV`, en sık sınıfı tahmin eden baseline'ı, ölçekli ANN'yi ve ölçekleme kullanmayan Random Forest'ı eğitim kümesinde değerlendirir. En yüksek ortalama CV F1'i veren ayarlar seçilir ve modeller tüm eğitim kümesinde yeniden fit edilir."""),
    ("code", """from time import perf_counter

from src.siniflandirma import (
    X_y_hazirla,
    ann_validation_egrisi,
    cv_duzeni,
    degerlendir,
    karmasiklik_matrisleri,
    mimari_tablosu,
    model_tanimlari,
    modelleri_sec,
)

X_train, X_test, y_train, y_test = X_y_hazirla(df, train_idx, test_idx)
cv = cv_duzeni()
baslangic = perf_counter()
aramalar = modelleri_sec(X_train, y_train, model_tanimlari(sayisal, kategorik), cv)
print(f"Model seçimi ve refit süresi: {perf_counter() - baslangic:.1f} sn")"""),
    ("md", """### 6.4. ANN mimarisi ve doğrulama eğrisi

Mimari tablosu, her mimaride en yüksek CV F1'i veren alpha için katların eğitim ve CV F1 ortalamalarını ve standart sapmalarını gösterir. Eğride seçilen mimari sabit tutulur, yedi alpha değeri logaritmik eksende gösterilir ve gölge ortalamanın bir standart sapma çevresini belirtir."""),
    ("code", """display(mimari_tablosu(aramalar["ANN"]))
alpha_tablosu, ann_fig = ann_validation_egrisi(aramalar["ANN"], X_train, y_train, cv)
display(alpha_tablosu)"""),
    ("md", """### 6.5. Son değerlendirme

Yeniden fit edilen modeller eğitim ve test kümelerinde ölçülür. Precision, recall ve F1 pozitif sınıfa göre, macro F1 iki sınıfın F1 ortalaması olarak hesaplanır. Baseline hiç pozitif tahmin üretmediğinde precision tanımsızdır ve tabloda 0 gösterilir. Yorum sütunu, eğitim ve test F1 skorlarından aşırı veya eksik uyumu değerlendirmek için boş bırakılır.

ROC AUC, karar eşiğinden bağımsız olarak pozitif sınıf olasılıklarından hesaplanır ve specificity, yaşayanların doğru tanınma oranını verir."""),
    ("code", """sonuc_tablosu, egitim_metrikleri = degerlendir(
    aramalar, X_train, y_train, X_test, y_test, egitim_ayrintisi=True,
)
display(sonuc_tablosu)
display(egitim_metrikleri)
cikti_dizini = Path("ciktilar")
cikti_dizini.mkdir(exist_ok=True)
sonuc_tablosu.to_csv(cikti_dizini / "siniflandirma_sonuclar.csv", index=False)"""),
    ("md", """### 6.6. Karmaşıklık matrisleri

ANN ve Random Forest için test kümesindeki gerçek ve tahmin edilen sınıfların adetleri yan yana gösterilir."""),
    ("code", """matris_fig = karmasiklik_matrisleri(aramalar, X_test, y_test)"""),
    ("md", """### 6.7. ROC eğrisi

Test ROC eğrilerinde ANN ve Random Forest için AUC ve 0,5 eşik karar noktası gösterilir."""),
    ("code", """from src.siniflandirma import esik_ayari, roc_egrisi

siniflandirma_roc_fig = roc_egrisi(aramalar, X_test, y_test)"""),
    ("md", """### 6.8. Karar eşiği ayarı

Eşik yalnız eğitim kümesinde beş katlı tabakalı CV ile ortalama F1'i en yükseğe çıkaracak biçimde seçilir. Tablodaki CV F1, eşiğin seçildiği katlarda hesaplandığı için iyimserdir; bağımsız ölçüm test F1'dir."""),
    ("code", """display(esik_ayari(aramalar, X_train, y_train, X_test, y_test, cv).round(3))"""),
    ("md", """## 7. Regresyon

### 7.1. Problem ve hedef

Bir gözlem bir hasta yatışıdır. X, 36 ortak özelliği içerir. Dolar cinsinden yatış maliyeti sürekli bir değerdir. Hedef `y = log1p(totcst)`, sağa çarpıklığı ve yüksek maliyetlerin hata üzerindeki ağırlığını azaltır. Ortak bölmeden sonra eksik veya pozitif olmayan maliyetler her kümede ayrı süzülür."""),
    ("md", """### 7.2. Özellikler ve hedef

Süzme öncesi ve sonrası eğitim ve test satır sayıları gösterilir."""),
    ("code", """from src import regresyon

Xr_train, Xr_test, yr_train, yr_test = regresyon.X_y_hazirla(df, train_idx, test_idx)
print(f"Eğitim satırları (önce → sonra): {len(train_idx)} → {len(Xr_train)}")
print(f"Test satırları (önce → sonra): {len(test_idx)} → {len(Xr_test)}")
reg_sayisal, reg_kategorik = tur_ayir(Xr_train, Xr_train.columns)"""),
    ("md", """### 7.3. Çapraz doğrulama ve model seçimi

Baseline, katın eğitim parçasındaki ortalama log maliyeti tahmin eder. Ridge ölçekli, Random Forest ölçeklemesiz ön işlemeyi kendi pipeline'ında öğrenir. Karıştırılmış beş katlı `KFold` (`random_state=42`) ile yalnız eğitim kümesinde ortalama CV RMSE en aza indirilir. Seçilen ayarlar tüm eğitim kümesinde yeniden fit edilir."""),
    ("code", """reg_cv = regresyon.cv_duzeni()
reg_tanimlar = regresyon.model_tanimlari(reg_sayisal, reg_kategorik)
reg_baslangic = perf_counter()
reg_aramalar = regresyon.modelleri_sec(Xr_train, yr_train, reg_tanimlar, reg_cv)
print(f"Regresyon model seçimi ve refit süresi: {perf_counter() - reg_baslangic:.1f} sn")"""),
    ("md", """### 7.4. Ayar araması tabloları

Ridge için her alpha, Random Forest için her `min_samples_leaf` ve `max_features` birleşiminde kat eğitim ve CV RMSE ortalamaları ile standart sapmaları gösterilir."""),
    ("code", """display(regresyon.arama_tablosu(reg_aramalar["Ridge"]))
display(regresyon.arama_tablosu(reg_aramalar["Random Forest"]))"""),
    ("md", """### 7.5. Son değerlendirme

Eğitim ve test için MAE, MSE, RMSE ve R² log ölçekte hesaplanır. MAPE (%), MAE ($) ve R² ($), `expm1` ile geri dönüştürülen maliyetlerden hesaplanır. Yorum sütunu boş bırakılır.

Smearing düzeltmesiyle elde edilen dolar ölçütleri 7.9'da gösterilir."""),
    ("code", """reg_sonuc_tablosu = regresyon.degerlendir(reg_aramalar, Xr_train, yr_train, Xr_test, yr_test)
display(reg_sonuc_tablosu)
reg_cikti_dizini = Path("ciktilar")
reg_cikti_dizini.mkdir(exist_ok=True)
reg_sonuc_tablosu.to_csv(reg_cikti_dizini / "regresyon_sonuclar.csv", index=False)"""),
    ("md", """### 7.6. Gerçek ve tahmin edilen maliyet

Test kümesinde log maliyetler eşit ölçekli eksenlerde `y = x` çizgisi ve test R² ile gösterilir."""),
    ("code", """reg_gercek_tahmin_fig = regresyon.gercek_tahmin_grafigi(reg_aramalar, Xr_test, yr_test)"""),
    ("md", """### 7.7. Artıklar

Test kümesinde yatay eksen tahmini, dikey eksen gerçek değer eksi tahmini gösterir. Değerler log ölçektedir."""),
    ("code", """reg_artik_fig = regresyon.artik_grafigi(reg_aramalar, Xr_test, yr_test)"""),
    ("md", """### 7.8. Random Forest özellik önemi

Seçilen Random Forest modelinin safsızlık tabanlı önem değerlerinden ilk 15 dönüştürülmüş özellik gösterilir."""),
    ("code", """reg_rf_onem_fig = regresyon.rf_onem_grafigi(reg_aramalar["Random Forest"])"""),
    ("md", """### 7.9. Dolar ölçeğinde geri dönüşüm (smearing)

Log ölçekte beklenen karesel hatayı en aza indiren tahminin `expm1` dönüşümü, koşullu ortalama maliyeti düşük tahmin eder. Duan katsayısı `S = ortalama(exp(artık))`, kat dışı eğitim artıklarından hesaplanır ve `exp(tahmin) * S - 1` dönüşümünde kullanılır."""),
    ("code", """display(regresyon.smearing_tablosu(reg_aramalar, Xr_train, yr_train, Xr_test, yr_test, reg_cv).round(3))"""),
    ("md", """## 8. Kümeleme

### 8.1. Problem ve özellikler

Kümeleme denetimsizdir ve tek bir doğru küme ataması yoktur. `hospdead` ile tabakalanmış ortak eğitim/test bölmesi korunur. Hedefler ve sızıntı alanları uzaklık, k seçimi ve model uyumu hesaplarına girmez.

- Kullanılan 15 alan `age`, `num.co`, `scoma`, `meanbp`, `wblc`, `hrt`, `resp`, `temp`, `pafi`, `alb`, `bili`, `crea`, `sod`, `ph` ve `adlsc` sütunlarıdır. Bunlar 3. gün fizyolojisini, yaşı, eşlik eden hastalık sayısını ve günlük yaşam aktivitesini kapsar.
- `sps` ve `aps` bileşik skorları fizyolojik ölçümleri yeniden sayar. `surv2m`, `surv6m`, `prg2m` ve `prg6m` sonuç tahminlerini içerir.
- `sex`, `dzgroup`, `dzclass`, `income`, `race` ve `ca` için one-hot sütunlarının Öklid uzaklığına getireceği ağırlık önlenir. `edu` ve `income` sosyoekonomik, `hday` idari alanlardır. `glucose`, `bun`, `urine` ve `adlp` %40'tan fazla eksiktir. `diabetes` ve `dementia` ikili alanlardır.
- Sağa çarpık `wblc`, `bili` ve `crea` sütunlarına `log1p` uygulanır. Aykırı değerler K-Means merkezlerini çektiği için her sütun eğitimde öğrenilen %1 ve %99 yüzdeliklerine kırpılır (slayt s. 14)."""),
    ("md", """### 8.2. Ön işleme

İşlem sırası seçili sütunlarda `log1p`, yüzdelik kırpma, medyan doldurma ve z-skor ölçeklemedir. K-Means Öklid uzaklığı kullanır; ölçeklenmezse `pafi` gibi yüzlerle ölçülen sütunlar, `ph` gibi ondalık farklarla değişen sütunları uzaklıkta bastırır. z-skor her sütunu ortalama 0, standart sapma 1 yapar. Kırpma sınırları, medyanlar, ortalamalar ve standart sapmalar yalnız eğitimde öğrenilir ve teste uygulanır."""),
    ("code", """from time import perf_counter as km_perf_counter

from threadpoolctl import threadpool_limits as km_threadpool_limits

from src import kumeleme as kume

km_baslangic = km_perf_counter()
km_X_train, km_X_test = kume.kumeleme_verisi(df, train_idx, test_idx)
km_on_isleyici = kume.on_isleyici_kume()
km_Z_train = km_on_isleyici.fit_transform(km_X_train)
km_Z_test = km_on_isleyici.transform(km_X_test)
print(f"Kümeleme boyutları: eğitim {km_Z_train.shape}, test {km_Z_test.shape}")"""),
    ("md", """### 8.3. Küme sayısı

SSE ve önceki k değerine göre yüzde düşüş `k=1…8` için gösterilir. `k=1` için SSE, TSS'ye eşittir (slayt s. 91–92). Normalize SSE eğrisi uçlarını birleştiren doğrunun en az 0,25 altında kalan en uzak iç nokta dirsek olarak seçilir. Ortalama silüet `k≥2` için tüm eğitim satırlarında hesaplanır (s. 84). `SECILEN_K` en yüksek silüete göre atanır."""),
    ("code", """km_tarama = kume.k_tarama(km_Z_train, range(1, 9))
display(km_tarama.round(4))
km_tarama_fig = kume.dirsek_silhuet_grafigi(km_tarama)
km_dirsek_esigi = 0.25
km_dirsek_k, km_dirsek_sapmasi = kume.dirsek_onerisi(km_tarama, esik=km_dirsek_esigi)
km_silhuet_k = kume.k_onerisi(km_tarama)
SECILEN_K = km_silhuet_k
if km_dirsek_k is None:
    print(f"Dirsek: belirgin dirsek yok (en büyük sapma {km_dirsek_sapmasi:.2f} < {km_dirsek_esigi:.2f})")
else:
    print(f"Dirsek önerisi: {km_dirsek_k}")
print(f"Silüet önerisi: {km_silhuet_k} | Seçilen k: {SECILEN_K}")"""),
    ("md", """### 8.4. Küme içi bütünlük ve kümeler arası ayrılık

K-Means eğitimde `k-means++` ve 10 başlatmayla fit edilir. SSE küme ortalamalarına, TSS genel ortalamaya göre kareler toplamıdır. SSB, küme ortalamalarının genel ortalamaya karesel uzaklıklarının küme boyutlarıyla ağırlıklı toplamıdır. `SSE + SSB − TSS` özdeşlik farkını gösterir (slayt s. 81–82). Silüet tablosu ve grafiği tüm eğitim satırlarını kullanır."""),
    ("code", """km_model = kume.kmeans_fit(km_Z_train, SECILEN_K)
km_etiketler = km_model.labels_
km_kareler = kume.butunluk_ayrilik(km_Z_train, km_etiketler)
print(", ".join(f"{km_ad} = {km_kareler[km_ad]:.2f}" for km_ad in ("SSE", "SSB", "TSS")))
print(f"Özdeşlik farkı (SSE+SSB−TSS) = {km_kareler['SSE+SSB−TSS']:.3e}")
display(kume.kume_silhuet_tablosu(km_Z_train, km_etiketler).round(4))"""),
    ("code", """km_silhuet_fig = kume.silhuet_grafigi(km_Z_train, km_etiketler)"""),
    ("md", """### 8.5. Başlangıç duyarlılığı

Başlangıç merkezlerinin etkisi aynı k ile ölçülür. On farklı tohumla tek başlatmalı `random` SSE değerlerinin min/ort/maks özeti, on başlatmalı `k-means++` ile seçilen SSE ile karşılaştırılır."""),
    ("code", """display(kume.baslangic_duyarliligi(km_Z_train, SECILEN_K).round(2))"""),
    ("md", """### 8.6. Rastgele veriyle kıyas

K-Means rastgele veriye de küme atar (slayt s. 79, 94–96). Ölçeklenmiş eğitim sütunları bağımsız karıştırılır ve aynı k ile 20 tekrar yapılır. SSE ve silüet her tekrarda tüm eğitim satırlarından hesaplanır. Dikey çizgi gerçek değeri gösterir."""),
    ("code", """km_kiyas, km_kiyas_fig = kume.rastgele_kiyas(km_Z_train, SECILEN_K)
display(km_kiyas.round(4))"""),
    ("md", """### 8.7. PCA ve profil ısı haritası

İki PCA bileşeni yalnız görselleştirme için eğitimde öğrenilir. Hasta yatışları ve X işaretli küme merkezleri aynı düzleme yansıtılır. Isı haritası her kümenin ortalama z-skorlarını gösterir."""),
    ("code", """km_pca_fig = kume.pca_grafigi(km_Z_train, km_etiketler, km_model)
km_isi_fig = kume.profil_isi_haritasi(
    km_Z_train, km_etiketler, km_on_isleyici.get_feature_names_out(),
)"""),
    ("md", """### 8.8. Eğitim profilleri ve test atamaları

Eğitim profillerinde fizyolojik değerlerin ve diğer sayısal özelliklerin medyanları ham birimlerle gösterilir. `hospdead`, `totcst`, `dzgroup` ve `sex` profilde yalnız alan yorumu için kullanılır ve modele girmez. Maliyet medyanı ve tanı grubu oranı ilgili alanı dolu olan kayıtlarla hesaplanır. Test yatışları yeniden fit yapılmadan en yakın eğitim merkezine atanır. Her kümenin boyutu ve hastane mortalitesi oranı gösterilir."""),
    ("code", """km_profil = kume.kume_profili(df.loc[train_idx], km_etiketler)
display(km_profil.round(3).T)

with km_threadpool_limits(limits=2):
    km_test_etiketler = km_model.predict(km_Z_test)
km_test_profil = (
    df.loc[test_idx, [SINIF_HEDEF]].assign(küme=km_test_etiketler)
    .groupby("küme")[SINIF_HEDEF].agg(n="size", **{"hospdead oranı": "mean"})
    .reindex(range(SECILEN_K))
)
km_test_profil["n"] = km_test_profil["n"].fillna(0).astype(int)
display(km_test_profil.round(3))"""),
    ("md", """### 8.9. Dış ölçütler

`hospdead` ve `dzgroup` ayrı ayrı değerlendirilir (slayt s. 93). Küme j içinde i sınıfının oranı pᵢⱼ ise entropi −Σᵢ pᵢⱼ log₂(pᵢⱼ), saflık maxᵢ pᵢⱼ olarak hesaplanır. Ağırlıklı ölçütlerde ağırlıklar, etiketi bilinen küme üyelerinin sayısıdır. Taban değerler, ilgili etiketi bilinen tüm eğitim satırları tek küme kabul edilerek hesaplanır."""),
    ("code", """for km_sutun in (SINIF_HEDEF, "dzgroup"):
    km_taban = kume.taban_olcutler(df.loc[train_idx, km_sutun])
    print(f"{km_sutun} | Taban entropi = {km_taban['entropi']:.4f} | Taban saflık = {km_taban['saflık']:.4f}")

for km_sutun in (SINIF_HEDEF, "dzgroup"):
    km_dis_tablo, km_entropi, km_saflik = kume.dis_olcutler(km_etiketler, df.loc[train_idx, km_sutun])
    print(f"{km_sutun} | Ağırlıklı entropi = {km_entropi:.4f} | Ağırlıklı saflık = {km_saflik:.4f}")
    display(km_dis_tablo.round(4))
print(f"Kümeleme süresi: {km_perf_counter() - km_baslangic:.1f} sn")"""),
    ("md", """## 9. Sızıntı deneyi

### 9.1. Sınıflandırma senaryoları

- Olay sonrası sütunlar (`death`, `d.time`, `slos`, `sfdm2`) tahmin anından sonra öğrenildiği için ortak X'ten çıkarılır.
- Süreç içi sütunlar (`avtisst`, `dnr`, `dnrday`) yatış sırasında oluştuğu için tahmin anında bilinmeyebilir ve ortak X'ten çıkarılır.
- Maliyet türevleri (`totmcst`, `charges`) gerçekleşen yatış maliyetini yansıttığı için ortak X'ten çıkarılır.
- SUPPORT sağkalım tahminleri (`surv2m`, `surv6m`) modelin geliştirildiği Faz I hastalarını da kapsar. Bu sütunlar ve hekim tahminleri (`prg2m`, `prg6m`) ortak X'ten hem ayrı gruplar halinde hem birlikte çıkarılır.

Bölüm 6 ve 7'de ayarlar yalnız eğitim CV'siyle seçilip sabitlendiğinden bölüm 9'da test skorları yalnız gösterim içindir ve hiçbir seçim test skoruna göre yapılmaz. Her görevde aynı eğitim/test bölmesi ve ilgili bölümün CV düzeni kullanılır."""),
    ("code", """from time import perf_counter as sz_perf_counter

from src import sizinti as sz

sz_baslangic = sz_perf_counter()
sz_sinif_senaryolari = sz.siniflandirma_senaryolari(df)
display(sz.siniflandirma_sizinti_tablosu(df, train_idx, test_idx, sz_sinif_senaryolari).round(4))"""),
    ("md", """### 9.2. Regresyon senaryoları (log1p maliyet)"""),
    ("code", """sz_reg_senaryolari = sz.regresyon_senaryolari(df)
display(sz.regresyon_sizinti_tablosu(df, train_idx, test_idx, sz_reg_senaryolari).round(4))"""),
    ("md", """### 9.3. Tek tek sızıntı sütunu

Ortak X tabanına her sızıntı sütunu tek başına eklenir. Her satırda 100 ağaçlı sabit Random Forest modelleriyle test skorları hesaplanır."""),
    ("code", """display(sz.tek_tek_ekleme_tablosu(df, train_idx, test_idx).round(4))"""),
    ("md", """### 9.4. `dnrday` ve `slos` eşitliği

`dnrday = slos` eşleşme oranı, eksik `dnr` grubu dahil her grubun tüm satırları üzerinden hesaplanır."""),
    ("code", """display(sz.dnrday_slos_kaniti(df).round(4))"""),
    ("md", """### 9.5. Ön işleme sızıntısı

Ön işleme yalnız eğitim verisinde veya eğitim ve testin birleşiminde fit edilir. Her iki durumda MLP yalnız eğitimde fit edilir. Tek tohumdaki fark yanıltıcı olabileceği için aynı beş tohum iki durumda da kullanılır. Ölçekleyici ortalamaları ortak sayısal sütunlarda ham ölçekte ve eğitim standart sapmasına bölünerek karşılaştırılır."""),
    ("code", """sz_ayrinti, sz_ozet = sz.on_isleme_sizintisi(df, train_idx, test_idx)
display(sz_ayrinti.round(4))
display(sz_ozet)
display(sz.olcekleyici_farki(df, train_idx, test_idx).round(4))"""),
    ("md", """### 9.6. Özellik seçimi sızıntısı

Eğitim etiketleriyle eşlenen saf gürültüde `SelectKBest`, CV'den önce veya Pipeline içinde her katta fit edilir. Doğru AUC'nin 0,5'in biraz altında çıkması, beş katlı CV'deki dalgalanma ve saf gürültüde tabakalı CV'nin bilinen hafif negatif sapmasıyla açıklanır."""),
    ("code", """display(sz.secim_sizintisi(df.loc[train_idx, SINIF_HEDEF]).round(4))
print(f"Sızıntı deneyi süresi: {sz_perf_counter() - sz_baslangic:.1f} sn")"""),
    ("md", """## 10. Ek deneyler

### 10.1. Eksiklik göstergesi

Sayısal eksiklik göstergeleri, sabit Random Forest ayarlarıyla yalnız eğitim CV'sinde karşılaştırılır. Ana modeller korunur. Regresyon RMSE değeri log1p ölçeğindedir."""),
    ("code", """from src import ek_deneyler

ek_deney_baslangic = perf_counter()
display(ek_deneyler.eksiklik_gostergesi_deneyi(df, train_idx, cv, reg_cv))
print(f"Eksiklik göstergesi deneyi süresi: {perf_counter() - ek_deney_baslangic:.1f} sn")"""),
    ("md", """### 10.2. Eğitim yılı, gelir ve ırk sütunları

`edu`, `income` ve `race` 3. günde bilinir ve hedefi ele vermez; bu yüzden ortak X'tedir. Katkıları, sütunlar çıkarılarak sabit Random Forest ayarlarıyla yalnız eğitim CV'sinde ölçülür. Ana modeller korunur. Regresyon RMSE değeri log1p ölçeğindedir."""),
    ("code", """sosyal_sutun_baslangic = perf_counter()
sosyal_sutun_tablo = ek_deneyler.sosyal_sutun_deneyi(df, train_idx, cv, reg_cv)
display(sosyal_sutun_tablo)
print(f"Sosyal sütun deneyi süresi: {perf_counter() - sosyal_sutun_baslangic:.1f} sn")"""),
    ("md", """### 10.3. Bölmeye duyarlılık

Ana sonuçlar tek bir bölmeye (`SEED = 42`) dayanır. Seçilmiş ANN ve Random Forest ayarları, aynı oranlı ve tabakalı 12 başka bölmede yeniden eğitilip test edilir. Ayarlar ana bölmenin eğitiminde seçildiği için bu tablo model seçiminde kullanılmaz; ana bölme değiştirilmez."""),
    ("code", """bolme_baslangic = perf_counter()
display(ek_deneyler.bolme_duyarliligi_deneyi(df))
print(f"Bölme duyarlılığı deneyi süresi: {perf_counter() - bolme_baslangic:.1f} sn")"""),
]


def yaz(yol=DEPO_KOKU / "odev.ipynb"):
    """Hücre kaynağından nbformat 4.5 uyumlu defteri yazar."""
    hucreler = []
    for no, (tur, kaynak) in enumerate(HUCRELER, start=1):
        hucre = {
            "cell_type": "code" if tur == "code" else "markdown",
            "id": f"hucre-{no:02d}",
            "metadata": {},
            "source": kaynak.splitlines(keepends=True),
        }
        if tur == "code":
            hucre.update(execution_count=None, outputs=[])
        hucreler.append(hucre)

    defter = {
        "cells": hucreler,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    Path(yol).write_text(json.dumps(defter, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def calistir():
    """Kod hücrelerini aynı ad alanında çalıştırır ve figürleri PNG olarak yazar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    # Yerel günlükte tablolar kırpılmasın.
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    from sklearn.exceptions import ConvergenceWarning

    os.chdir(DEPO_KOKU)
    cikti_dizini = DEPO_KOKU / "ciktilar"
    cikti_dizini.mkdir(exist_ok=True)
    ad_alani = {"__name__": "__main__"}
    sekil_no = 0
    sayilacak_uyarilar = (ConvergenceWarning, FutureWarning)
    for no, (tur, kaynak) in enumerate(HUCRELER, start=1):
        if tur != "code":
            continue
        baslangic = perf_counter()
        try:
            uyarilar = []
            with warnings.catch_warnings():
                onceki_goster = warnings.showwarning

                def uyari_goster(mesaj, kategori, dosya_adi, satir_no, file=None, line=None):
                    if issubclass(kategori, sayilacak_uyarilar):
                        uyarilar.append(kategori.__name__)
                    else:
                        onceki_goster(mesaj, kategori, dosya_adi, satir_no, file, line)

                warnings.showwarning = uyari_goster
                for kategori in sayilacak_uyarilar:
                    warnings.simplefilter("always", kategori)
                exec(compile(kaynak, f"<defter hücre {no}>", "exec"), ad_alani)
            if uyarilar:
                uyari_sayilari = Counter(uyarilar)
                ozet = ", ".join(f"{ad}={adet}" for ad, adet in sorted(uyari_sayilari.items()))
                print(f"[hücre {no}] uyarılar: {ozet}", flush=True)
            for numara in plt.get_fignums():
                sekil_no += 1
                fig = plt.figure(numara)
                fig.savefig(cikti_dizini / f"sekil_{sekil_no:02d}.png", dpi=150)
                plt.close(fig)
        except Exception:
            print(f"[hücre {no}] hata", file=sys.stderr, flush=True)
            traceback.print_exc()
            return 1
        print(f"[hücre {no}] tamam ({perf_counter() - baslangic:.2f} sn)", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("komut", choices=("yaz", "calistir"))
    if parser.parse_args().komut == "yaz":
        yaz()
        return 0
    return calistir()


if __name__ == "__main__":
    sys.exit(main())
