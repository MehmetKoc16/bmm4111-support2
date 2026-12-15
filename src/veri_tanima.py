"""Veri tanıma tabloları ve kaydetmeden döndürülen matplotlib figürleri."""

import matplotlib.pyplot as plt
import pandas as pd

from .veri import KIMLIK, REG_HEDEF, SINIF_HEDEF, regresyon_hedefi, tur_ayir


def eksik_tablo(df):
    """Eksik adet, oran ve türü sütun başına, azalan eksik oranıyla verir."""
    tablo = pd.DataFrame({
        "sütun": df.columns,
        "eksik_adet": df.isna().sum().to_numpy(),
        "oran": df.isna().mean().to_numpy(),
        "tür": df.dtypes.astype(str).to_numpy(),
    })
    return tablo.sort_values("oran", ascending=False, kind="stable", ignore_index=True)


def aykiri_ozet(df, sutunlar):
    """1,5 × IQR sınırlarını ve dolu gözlemler içindeki aykırı oranını verir."""
    satirlar = []
    for sutun in sutunlar:
        degerler = df[sutun].dropna()
        q1, q3 = degerler.quantile([0.25, 0.75])
        iqr = q3 - q1
        alt = q1 - 1.5 * iqr
        ust = q3 + 1.5 * iqr
        aykiri_adet = int((degerler.lt(alt) | degerler.gt(ust)).sum())
        oran = aykiri_adet / len(degerler) if len(degerler) else float("nan")
        satirlar.append((sutun, alt, ust, aykiri_adet, oran))
    return pd.DataFrame(satirlar, columns=["sütun", "alt_sınır", "üst_sınır", "aykırı_adet", "oran"])


def tutarsizlik_kontrolleri(df):
    """Mevcut sütunların tutarsızlık ve kategori adetlerini raporlar."""
    yinelenen = df.drop(columns=KIMLIK, errors="ignore").duplicated().sum()
    satirlar = [("Yinelenen satır (id hariç, ilk kayıt hariç)", "", "", int(yinelenen))]

    if REG_HEDEF in df.columns:
        maliyet = df[REG_HEDEF]
        satirlar.append(("Maliyet", REG_HEDEF, "<= 0", int(maliyet.le(0).sum())))
        if "charges" in df.columns:
            satirlar.append(("Maliyet", REG_HEDEF, "> charges", int(maliyet.gt(df["charges"]).sum())))

    fizyolojik_kurallar = [
        ("age", "< 18 veya > 110", lambda s: s.lt(18) | s.gt(110)),
        ("temp", "< 30 veya > 45", lambda s: s.lt(30) | s.gt(45)),
        ("sod", "<= 0", lambda s: s.le(0)),
        ("hrt", "<= 0", lambda s: s.le(0)),
        ("resp", "<= 0", lambda s: s.le(0)),
        ("meanbp", "<= 0", lambda s: s.le(0)),
    ]
    for sutun, kural, kontrol in fizyolojik_kurallar:
        if sutun in df.columns:
            satirlar.append(("Fizyoloji", sutun, kural, int(kontrol(df[sutun]).sum())))

    _, kategorik = tur_ayir(df, df.columns)
    for sutun in kategorik:
        for deger, adet in df[sutun].dropna().value_counts().items():
            if adet > 0:
                satirlar.append(("Kategori", sutun, deger, int(adet)))

    return pd.DataFrame(satirlar, columns=["kontrol", "sütun", "değer / kural", "adet"])


def sinif_dagilimi(df):
    """hospdead sınıflarının adetlerini ve dolu hedefler içindeki oranlarını verir."""
    adet = df[SINIF_HEDEF].value_counts().sort_index()
    return pd.DataFrame({"adet": adet, "oran": adet / adet.sum()})


def eksik_orani_grafigi(df):
    """Sütunların eksik veri yüzdelerini yatay çubuklarla gösterir."""
    tablo = eksik_tablo(df)
    fig, ax = plt.subplots(figsize=(9, max(3, 0.24 * len(tablo))), layout="constrained")
    ax.barh(tablo["sütun"], 100 * tablo["oran"])
    ax.invert_yaxis()
    ax.set(xlabel="Eksik (%)", title="Sütunlara göre eksik veri")
    return fig


def maliyet_histogrami(df):
    """Gözlenen ham maliyeti ve geçerli regresyon hedefini yan yana gösterir."""
    _, log_hedef = regresyon_hedefi(df)
    fig, (ham_ax, log_ax) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ham_ax.hist(df[REG_HEDEF].dropna(), bins=40)
    ham_ax.set(xlabel=REG_HEDEF, ylabel="Adet", title="Ham maliyet (dolu kayıtlar)")
    log_ax.hist(log_hedef, bins=40)
    log_ax.set(xlabel=f"log1p({REG_HEDEF})", ylabel="Adet", title="Log maliyet (pozitif kayıtlar)")
    return fig


def sinif_dagilimi_grafigi(df):
    """hospdead sınıflarının gözlem adetlerini gösterir."""
    tablo = sinif_dagilimi(df)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.bar(tablo.index.astype(str), tablo["adet"])
    ax.set(xlabel=SINIF_HEDEF, ylabel="Adet", title="Hastane mortalitesi")
    return fig


def kutu_grafigi(df, sutunlar):
    """Seçilen sayısal sütunları kendi eksenlerinde gösterir."""
    sutunlar = list(sutunlar)
    fig, eksenler = plt.subplots(
        1, max(1, len(sutunlar)), figsize=(max(3, 2.6 * len(sutunlar)), 4),
        squeeze=False, layout="constrained",
    )
    for ax, sutun in zip(eksenler[0], sutunlar):
        ax.boxplot(df[sutun].dropna().to_numpy(), whis=1.5)
        ax.set_title(sutun)
        ax.set_xticks([])
    return fig
