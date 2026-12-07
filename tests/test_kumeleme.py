import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src import kumeleme as kume


@pytest.fixture
def uc_kumeli_veri():
    Z, _ = make_blobs(
        n_samples=360, centers=[(-8, -6), (0, 8), (8, -6)], cluster_std=0.35,
        random_state=0,
    )
    return Z


def test_ozellikler_hedef_ve_sizinti_icermez():
    """Hedefler ve sızıntı alanları eğitim ve test uzaklıklarına girmemeli."""
    sizintilar = ["hospdead", "totcst", "death", "slos", "avtisst", "dnrday", "surv2m", "sps"]
    sutunlar = kume.KUMELEME_OZELLIKLERI + sizintilar
    df = pd.DataFrame(1.0, index=[10, 20, 30], columns=sutunlar)
    X_train, X_test = kume.kumeleme_verisi(df, [30, 10], [20])

    assert len(kume.KUMELEME_OZELLIKLERI) == 15
    assert set(kume.KUMELEME_OZELLIKLERI).isdisjoint(sizintilar)
    assert X_train.columns.tolist() == X_test.columns.tolist() == kume.KUMELEME_OZELLIKLERI
    assert X_train.index.tolist() == [30, 10]
    assert X_test.index.tolist() == [20]


def test_on_isleme_yalniz_egitimde_fit():
    """Test dağılımı, log dönüşümünden sonra eğitimde öğrenilen istatistikleri değiştirmemeli."""
    sutunlar = kume.KUMELEME_OZELLIKLERI
    ham = pd.DataFrame(np.arange(1, 61, dtype=float).reshape(4, 15), columns=sutunlar)
    ham.loc[0, "wblc"] = np.nan
    X_train, X_test = kume.kumeleme_verisi(ham, [0, 1, 2], [3])
    X_test = X_test * 1000

    isleyici = kume.on_isleyici_kume()
    Z_train = isleyici.fit_transform(X_train)
    beklenen = X_train.copy()
    beklenen[kume.LOG_SUTUNLARI] = np.log1p(beklenen[kume.LOG_SUTUNLARI])
    medyanlar = beklenen.median()
    ortalamalar = beklenen.fillna(medyanlar).mean()
    scaler = isleyici.named_steps["scaler"]
    imputer = isleyici.named_steps["imputer"]

    np.testing.assert_array_equal(isleyici.get_feature_names_out(), sutunlar)
    np.testing.assert_allclose(imputer.statistics_, medyanlar)
    np.testing.assert_allclose(scaler.mean_, ortalamalar)
    np.testing.assert_allclose(Z_train.mean(axis=0), 0, atol=1e-12)
    test_loglu = X_test.copy()
    test_loglu[kume.LOG_SUTUNLARI] = np.log1p(test_loglu[kume.LOG_SUTUNLARI])
    np.testing.assert_allclose(isleyici.transform(X_test), (test_loglu - ortalamalar) / scaler.scale_)
    np.testing.assert_allclose(imputer.statistics_, medyanlar)
    np.testing.assert_allclose(scaler.mean_, ortalamalar)


def test_uc_belirgin_kumede_k_onerisi_uc(uc_kumeli_veri):
    """İyi ayrılmış üç kümede en yüksek silüet üç merkezi seçmeli."""
    tablo = kume.k_tarama(uc_kumeli_veri, range(2, 9))
    assert tablo["k"].tolist() == list(range(2, 9))
    assert kume.k_onerisi(tablo) == 3


def test_ssb_arti_sse_tss_e_esit(uc_kumeli_veri):
    """Küme içi ve kümeler arası kareler toplamı, genel toplamı ve model SSE'sini doğrulamalı."""
    model = kume.kmeans_fit(uc_kumeli_veri, 3)
    olcutler = kume.butunluk_ayrilik(uc_kumeli_veri, model.labels_, model.cluster_centers_)
    assert np.isclose(olcutler["SSB"] + olcutler["SSE"], olcutler["TSS"])
    assert np.isclose(olcutler["SSE"], model.inertia_)
    boyutlar = np.bincount(model.labels_)
    merkez_farklari = model.cluster_centers_ - uc_kumeli_veri.mean(axis=0)
    assert np.isclose(olcutler["SSB"], boyutlar @ np.square(merkez_farklari).sum(axis=1))


def test_entropi_ve_saflik_elle_hesapla_ayni():
    """Saf ve karışık kümelerin ölçütleri elle hesaplanan ağırlıklı değerlerle eşleşmeli."""
    tablo, entropi, saflik = kume.dis_olcutler(
        [0, 0, 0, 1, 1, 1, 1], ["a", "a", "a", "a", "b", "b", "b"],
    )
    karisik_entropi = 0.5 - 0.75 * np.log2(0.75)

    assert tablo["n"].tolist() == [3, 4]
    assert tablo["entropi"].tolist() == pytest.approx([0.0, karisik_entropi])
    assert tablo["saflık"].tolist() == pytest.approx([1.0, 0.75])
    assert entropi == pytest.approx(4 * karisik_entropi / 7)
    assert saflik == pytest.approx(6 / 7)


def test_rastgele_kiyas_gercek_kumeleri_ayirir(uc_kumeli_veri):
    """Sütun ilişkileri karıştırıldığında sentetik kümelerin silüeti zayıflamalı."""
    tablo, fig = kume.rastgele_kiyas(uc_kumeli_veri, 3, tekrar=5)
    try:
        assert tablo.loc["silüet", "Gerçek"] > tablo.loc["silüet", "Rastgele maks"]
        assert isinstance(fig, Figure)
    finally:
        plt.close(fig)


def test_ayni_seed_ayni_etiketler(uc_kumeli_veri):
    """Sabit tohumla aynı eğitim verisi yeniden fit edildiğinde atamalar değişmemeli."""
    ilk = kume.kmeans_fit(uc_kumeli_veri, 3)
    ikinci = kume.kmeans_fit(uc_kumeli_veri, 3)
    np.testing.assert_array_equal(ilk.labels_, ikinci.labels_)


def test_grafikler_figure_dondurur(uc_kumeli_veri):
    """Defter tarama, PCA ve profil grafiklerini Matplotlib figürü olarak alabilmeli."""
    model = kume.kmeans_fit(uc_kumeli_veri, 3)
    tarama = kume.k_tarama(uc_kumeli_veri, range(2, 5))
    grafikler = [
        kume.dirsek_silhuet_grafigi(tarama),
        kume.pca_grafigi(uc_kumeli_veri, model.labels_, model),
        kume.profil_isi_haritasi(uc_kumeli_veri, model.labels_, ["x", "y"]),
    ]
    try:
        assert all(isinstance(fig, Figure) for fig in grafikler)
        assert [len(fig.axes) for fig in grafikler] == [2, 1, 2]
    finally:
        for fig in grafikler:
            plt.close(fig)
