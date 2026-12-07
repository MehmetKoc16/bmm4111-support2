import numpy as np
import pandas as pd

from src import sizinti, veri


def test_hedefler_hicbir_senaryoda_yok(hasta_verisi):
    """Her iki görevin hedefi de X dışında kalmalı, böylece biri diğerini sızdırmaz."""
    hedefler = {veri.SINIF_HEDEF, veri.REG_HEDEF}
    for senaryolari_kur in (sizinti.siniflandirma_senaryolari, sizinti.regresyon_senaryolari):
        for sutunlar in senaryolari_kur(hasta_verisi).values():
            assert hedefler.isdisjoint(sutunlar)


def test_senaryolar_yalniz_ilgili_grubu_ekler(hasta_verisi):
    """Bir skor farkını ilgili sütun grubuna bağlamak için diğer gruplar sabit kalmalı."""
    tahminler = ["surv2m", "surv6m", "prg2m", "prg6m"]
    df = hasta_verisi.assign(**{sutun: 0.5 for sutun in tahminler})
    ortak = veri.ozellik_sutunlari(df)
    ortak_senaryolar = {
        "Sızıntısız (ortak X)": ortak,
        "+ süreç içi (avtisst, dnr, dnrday)": ortak + ["avtisst", "dnr", "dnrday"],
        "+ olay sonrası (death, d.time, slos, sfdm2)": ortak + ["death", "d.time", "slos", "sfdm2"],
    }
    son_senaryo = {"Ortak X − surv/prg": [sutun for sutun in ortak if sutun not in tahminler]}
    beklenen_sinif = {
        **ortak_senaryolar,
        "+ süreç içi + olay sonrası": veri.sizintili_ozellik_sutunlari(df),
        **son_senaryo,
    }
    beklenen_reg = {
        **ortak_senaryolar,
        "+ maliyet türevleri (totmcst, charges)": ortak + ["totmcst", "charges"],
        **son_senaryo,
    }
    for senaryolari_kur, beklenen in (
        (sizinti.siniflandirma_senaryolari, beklenen_sinif),
        (sizinti.regresyon_senaryolari, beklenen_reg),
    ):
        assert list(senaryolari_kur(df).items()) == list(beklenen.items())
        eksik = df.drop(columns=["dnrday", "d.time", "charges", "surv2m"])
        for ad, sutunlar in senaryolari_kur(eksik).items():
            assert sutunlar == [sutun for sutun in beklenen[ad] if sutun in eksik.columns]


def test_sizintili_sutun_skoru_artirir():
    """Hedefin birebir kopyası, sinyal içermeyen ortak X'ten daha yüksek F1 vermeli."""
    y = np.arange(120) % 2
    df = pd.DataFrame({"age": 60, veri.SINIF_HEDEF: y, "death": y})
    senaryolar = sizinti.siniflandirma_senaryolari(df)
    ortak = "Sızıntısız (ortak X)"
    olay_sonrasi = "+ olay sonrası (death, d.time, slos, sfdm2)"
    tablo = sizinti.siniflandirma_sizinti_tablosu(
        df, df.index[:80], df.index[80:],
        {ad: senaryolar[ad] for ad in (ortak, olay_sonrasi)}, hizli=True,
    ).set_index("Senaryo")
    assert tablo.loc[olay_sonrasi, "Test F1"] > tablo.loc[ortak, "Test F1"]


def test_secim_sizintisi_gurultude_yanlis_yuksek():
    """Doğrulama etiketlerini özellik seçiminde kullanmak saf gürültüde AUC'yi şişirir."""
    y = np.arange(200) % 2
    tablo = sizinti.secim_sizintisi(y, n_gurultu=500, k=10, hizli=True).set_index("Senaryo")
    yanlis = tablo.loc["Yanlış: özellik seçimi CV'den önce", "CV ROC AUC ort"]
    dogru = tablo.loc["Doğru: seçim Pipeline içinde (her katta)", "CV ROC AUC ort"]
    assert yanlis > dogru + 0.15
    assert abs(dogru - 0.5) < 0.15


def test_on_isleme_sizintisi_iki_satir(hasta_verisi):
    """Sütun eleme değişse bile ölçekleyici farkı aynı özellikler üzerinden hesaplanmalı."""
    df = hasta_verisi.assign(glucose=100.0)
    train_idx, test_idx = df.index[:80], df.index[80:]
    df.loc[train_idx[:40], "glucose"] = np.nan
    df.loc[test_idx, "age"] += 50
    tablo = sizinti.on_isleme_sizintisi(df, train_idx, test_idx, hizli=True)
    assert tablo["Senaryo"].tolist() == [
        "Doğru: ön işleme yalnız eğitimde fit",
        "Yanlış: ön işleme bölmeden önce tüm veride fit",
    ]
    for metrik in ("Test F1", "Test ROC AUC"):
        assert tablo[metrik].between(0, 1).all()
    fark = tablo["Ölçekleyici ortalamasında en büyük fark"]
    assert (fark >= 0).all()
    yas_farki = abs(df.loc[train_idx, "age"].mean() - df["age"].mean())
    np.testing.assert_allclose(fark, [yas_farki, yas_farki])


def test_dnrday_slos_kaniti():
    """Eşleşme oranı eksik DNR grubunu ve gruptaki bütün satırları içermeli."""
    df = pd.DataFrame({
        "dnr": ["no dnr", "no dnr", "dnr after sadm", "dnr after sadm", "dnr after sadm", None],
        "dnrday": [3, 5, 2, 2, np.nan, 4],
        "slos": [3, 5, 2, 4, np.nan, 5],
    })
    tablo = sizinti.dnrday_slos_kaniti(df)
    assert len(tablo) == 3
    assert tablo.loc["no dnr", "n"] == 2
    assert tablo.loc["no dnr", "dnrday = slos oranı"] == 1.0
    assert tablo.loc["dnr after sadm", "n"] == 3
    assert tablo.loc["dnr after sadm", "dnrday = slos oranı"] == 1 / 3
    assert tablo.loc[tablo.index.isna(), "n"].item() == 1
    assert tablo.loc[tablo.index.isna(), "dnrday = slos oranı"].item() == 0.0
