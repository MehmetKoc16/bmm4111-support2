"""SUPPORT2 verisini yükleme ve görevler için ortak sütun seçimi."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from pandas.api.types import is_numeric_dtype

SEED = 42
SINIF_HEDEF = "hospdead"
REG_HEDEF = "totcst"

# Hasta kimliği yalnızca kayıtları tanımlar, klinik bir özellik değildir.
KIMLIK = ["id"]
# Ölüm göstergesi, takip/ölüm süresi, yatış süresi ve 2. ay işlevselliği
# taburculuk ya da ölüm sonrasında öğrenilen bilgilerdir.
OLAY_SONRASI = ["death", "d.time", "slos", "sfdm2"]
# Yatışın 3–25. günlerinin ortalama TISS puanı, DNR kararı ve karar günü
# yatış sırasında oluşur ve tahmin anında bilinmeyebilir.
SUREC_ICI_SUPHELI = ["avtisst", "dnr", "dnrday"]
# Maliyetin başka ölçümleri totcst ile sırasıyla r=0,95 ve r=0,87 ilişkilidir.
MALIYET_TUREVLERI = ["totmcst", "charges"]

UCI_API_URL = "https://archive.ics.uci.edu/api/dataset?id=880"


def veri_yukle(yol="data/support2.csv"):
    """Yerel CSV'yi okur, dosya yoksa UCI'den indirip saklar."""
    yol = Path(yol)
    if not yol.is_file():
        try:
            bilgi = requests.get(UCI_API_URL, timeout=120)
            bilgi.raise_for_status()
            veri_url = bilgi.json()["data"]["data_url"]
            yanit = requests.get(veri_url, timeout=120)
            yanit.raise_for_status()
            satirlar = yanit.content.decode("utf-8", errors="replace").splitlines()
            ilk_satir = satirlar[0] if satirlar else ""
            if "hospdead" not in ilk_satir or "totcst" not in ilk_satir:
                raise RuntimeError("UCI'den gelen dosya beklenen SUPPORT2 CSV'si değil.")
        except requests.RequestException as hata:
            raise RuntimeError(f"SUPPORT2 verisi UCI'den indirilemedi: {hata}") from hata
        except (KeyError, TypeError) as hata:
            raise RuntimeError("UCI yanıtından SUPPORT2 veri adresi alınamadı.") from hata

        yol.parent.mkdir(parents=True, exist_ok=True)
        # Başka bir okuma yarım yazılmış bir önbellek görmesin.
        gecici_yol = None
        try:
            with NamedTemporaryFile(dir=yol.parent, delete=False) as gecici:
                gecici_yol = Path(gecici.name)
                gecici.write(yanit.content)
            gecici_yol.replace(yol)
        finally:
            if gecici_yol is not None:
                gecici_yol.unlink(missing_ok=True)
    return pd.read_csv(yol)


def temizle(df):
    """Geçersiz ortalama tansiyonları NaN yapıp kopyayı ve değişiklik sayısını döndürür."""
    temiz = df.copy()
    gecersiz = temiz["meanbp"].le(0)
    # Yaşayan hastanın ortalama tansiyonu 0 olamaz. Sıfır, eksik değer kodu olabilir.
    # Kural her satıra sabit uygulanır ve veriden öğrenilmez. Bölmeden önce sızıntı yaratmaz.
    temiz["meanbp"] = temiz["meanbp"].mask(gecersiz, np.nan)
    return temiz, int(gecersiz.sum())


def ozellik_sutunlari(df):
    """Üç görevde de kullanılacak sütunları veri sırasıyla döndürür."""
    # Ödev kuralı gereği her iki hedef de bütün görevlerde özelliklerden çıkarılır.
    haric = set(
        KIMLIK + OLAY_SONRASI + SUREC_ICI_SUPHELI + MALIYET_TUREVLERI
        + [SINIF_HEDEF, REG_HEDEF]
    )
    return [sutun for sutun in df.columns if sutun not in haric]


def sizintili_ozellik_sutunlari(df):
    """Ortak kümeye yalnızca olay sonrası ve şüpheli süreç sütunlarını ekler."""
    return ozellik_sutunlari(df) + [
        sutun for sutun in OLAY_SONRASI + SUREC_ICI_SUPHELI if sutun in df.columns
    ]


def tur_ayir(df, sutunlar):
    """Verilen sütunları pandas türlerine göre sayısal ve kategorik ayırır."""
    sayisal, kategorik = [], []
    for sutun in sutunlar:
        grup = sayisal if is_numeric_dtype(df[sutun].dtype) else kategorik
        grup.append(sutun)
    return sayisal, kategorik


def regresyon_hedefi(df):
    """Pozitif maliyet maskesini ve geçerli satırların log1p hedefini döndürür."""
    maliyet = df[REG_HEDEF]
    gecerli = maliyet.notna() & maliyet.gt(0)
    return gecerli, np.log1p(maliyet.loc[gecerli])
