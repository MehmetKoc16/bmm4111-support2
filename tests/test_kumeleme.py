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
    alt_sinirlar = beklenen.quantile(0.01)
    ust_sinirlar = beklenen.quantile(0.99)
    kirpilmis = beklenen.clip(alt_sinirlar, ust_sinirlar, axis=1)
    medyanlar = kirpilmis.median()
    ortalamalar = kirpilmis.fillna(medyanlar).mean()
    scaler = isleyici.named_steps["scaler"]
    imputer = isleyici.named_steps["imputer"]

    np.testing.assert_array_equal(isleyici.get_feature_names_out(), sutunlar)
    np.testing.assert_allclose(imputer.statistics_, medyanlar)
    np.testing.assert_allclose(scaler.mean_, ortalamalar)
    np.testing.assert_allclose(Z_train.mean(axis=0), 0, atol=1e-12)
    test_loglu = X_test.copy()
    test_loglu[kume.LOG_SUTUNLARI] = np.log1p(test_loglu[kume.LOG_SUTUNLARI])
    test_kirpilmis = test_loglu.clip(alt_sinirlar, ust_sinirlar, axis=1)
    np.testing.assert_allclose(isleyici.transform(X_test), (test_kirpilmis - ortalamalar) / scaler.scale_)
    np.testing.assert_allclose(imputer.statistics_, medyanlar)
    np.testing.assert_allclose(scaler.mean_, ortalamalar)

    pandas_isleyici = kume.on_isleyici_kume().set_output(transform="pandas").fit(X_train)
    Z_test_df = pandas_isleyici.transform(X_test)
    assert Z_test_df.columns.tolist() == sutunlar
    assert Z_test_df.index.equals(X_test.index)
    np.testing.assert_allclose(Z_test_df, (test_kirpilmis - ortalamalar) / scaler.scale_)


def test_kirpici_sinirlari_yalniz_egitimden():
    """Test uç değerleri eğitim sınırlarına kırpılmalı ve bu sınırları değiştirmemeli."""
    X_train = pd.DataFrame({"num.co": [0.0, 100.0], "age": [20.0, 80.0]})
    X_test = pd.DataFrame({"num.co": [1000.0], "age": [-1000.0]})
    kirpici = kume.YuzdelikKirpici().fit(X_train)

    np.testing.assert_allclose(kirpici.transform(X_test), [[99.0, 20.6]])
    np.testing.assert_allclose(kirpici.alt_sinir_, [1.0, 20.6])
    np.testing.assert_allclose(kirpici.ust_sinir_, [99.0, 79.4])
    np.testing.assert_array_equal(kirpici.get_feature_names_out(), X_train.columns)


def test_kirpici_nan_korur():
    """Eksikler medyan adımına kalmalı ve eğitimde boş sütun kırpılmadan geçmeli."""
    X_train = np.array([[0.0, np.nan], [np.nan, np.nan], [10.0, np.nan]])
    kirpici = kume.YuzdelikKirpici(alt=10.0, ust=90.0).fit(X_train)

    np.testing.assert_allclose(kirpici.alt_sinir_, [1.0, np.nan], equal_nan=True)
    np.testing.assert_allclose(kirpici.ust_sinir_, [9.0, np.nan], equal_nan=True)
    np.testing.assert_allclose(
        kirpici.transform([[np.nan, 42.0], [20.0, np.nan]]),
        [[np.nan, 42.0], [9.0, np.nan]],
        equal_nan=True,
    )


def test_uc_belirgin_kumede_k_onerisi_uc(uc_kumeli_veri):
    """İyi ayrılmış üç kümede en yüksek silüet üç merkezi seçmeli."""
    tablo = kume.k_tarama(uc_kumeli_veri, range(1, 9))
    assert tablo["k"].tolist() == list(range(1, 9))
    assert kume.k_onerisi(tablo) == 3


def test_ssb_dogrudan_ve_ozdeslik():
    """Etiketlerden hesaplanan toplamlar, verilen merkezlerden bağımsız olarak özdeşliği sağlamalı."""
    Z = [[0, 0], [2, 0], [4, 3], [4, 5], [4, 7]]
    olcutler = kume.butunluk_ayrilik(Z, [10, 10, 30, 30, 30], merkezler=[[0, 0], [0, 0]])
    beklenen_ssb = 2 * ((1 - 2.8)**2 + (0 - 3)**2) + 3 * ((4 - 2.8)**2 + (5 - 3)**2)

    assert olcutler["SSE"] == pytest.approx(10)
    assert olcutler["SSB"] == pytest.approx(beklenen_ssb)
    assert olcutler["TSS"] == pytest.approx(50.8)
    assert olcutler["SSE+SSB−TSS"] == pytest.approx(0, abs=1e-12)


def test_k1_sse_tss_e_esit_ve_silhuet_nan(uc_kumeli_veri):
    """Tek kümede SSE genel dağılımı ölçmeli ve silüet tanımsız kalmalı."""
    tablo = kume.k_tarama(uc_kumeli_veri, [1, 2])
    tss = np.square(uc_kumeli_veri - uc_kumeli_veri.mean(axis=0)).sum()
    sse_iki = tablo.loc[1, "SSE"]

    assert tablo.loc[0, "SSE"] == pytest.approx(tss)
    assert np.isnan(tablo.loc[0, "silüet"])
    assert np.isnan(tablo.loc[0, "SSE düşüşü (%)"])
    assert tablo.loc[1, "SSE düşüşü (%)"] == pytest.approx(100 * (tss - sse_iki) / tss)


def test_yumusak_egride_dirsek_yok():
    """Sabit hızla düşen SSE eğrisi yapay bir dirsek üretmemeli."""
    tablo = pd.DataFrame({"k": range(1, 9), "SSE": range(80, 0, -10)})
    onerilen_k, sapma = kume.dirsek_onerisi(tablo)

    assert onerilen_k is None
    assert sapma == pytest.approx(0, abs=1e-12)


def test_belirgin_dirsek_bulunur(uc_kumeli_veri):
    """Üç ayrık blob için SSE düşüşü üçüncü merkezden sonra belirgin biçimde yavaşlamalı."""
    tablo = kume.k_tarama(uc_kumeli_veri, range(1, 9))
    onerilen_k, sapma = kume.dirsek_onerisi(tablo)

    assert onerilen_k == 3
    assert sapma >= 0.25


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


def test_taban_olcutler():
    """Tek kümede saflık çoğunluk oranına, entropi sınıf dağılımına karşılık gelmeli."""
    taban = kume.taban_olcutler([0, 0, 0, 1])

    assert taban["saflık"] == pytest.approx(0.75)
    assert taban["entropi"] == pytest.approx(0.8112781244591328)


def test_rastgele_kiyas_gercek_kumeleri_ayirir(uc_kumeli_veri):
    """Sütun ilişkileri karıştırıldığında sentetik kümelerin silüeti zayıflamalı."""
    tablo, fig = kume.rastgele_kiyas(uc_kumeli_veri, 3, tekrar=5)
    try:
        assert tablo.loc["silüet", "Gerçek"] > tablo.loc["silüet", "Rastgele maks"]
        assert tablo["Tüm rastgelelerden iyi"].dtype == bool
        assert tablo.loc[["SSE", "silüet"], "Tüm rastgelelerden iyi"].all()
        assert isinstance(fig, Figure)
    finally:
        plt.close(fig)


def test_ayni_seed_ayni_etiketler(uc_kumeli_veri):
    """Sabit tohumla aynı eğitim verisi yeniden fit edildiğinde atamalar değişmemeli."""
    ilk = kume.kmeans_fit(uc_kumeli_veri, 3)
    ikinci = kume.kmeans_fit(uc_kumeli_veri, 3)
    np.testing.assert_array_equal(ilk.labels_, ikinci.labels_)


def test_grafikler_figure_dondurur(uc_kumeli_veri):
    """Defter tarama, silüet, PCA ve profil grafiklerini Matplotlib figürü olarak alabilmeli."""
    model = kume.kmeans_fit(uc_kumeli_veri, 3)
    tarama = kume.k_tarama(uc_kumeli_veri, range(1, 5))
    grafikler = [
        kume.dirsek_silhuet_grafigi(tarama),
        kume.silhuet_grafigi(uc_kumeli_veri, model.labels_),
        kume.pca_grafigi(uc_kumeli_veri, model.labels_, model),
        kume.profil_isi_haritasi(uc_kumeli_veri, model.labels_, ["x", "y"]),
    ]
    try:
        assert all(isinstance(fig, Figure) for fig in grafikler)
        assert [len(fig.axes) for fig in grafikler] == [2, 1, 1, 2]
        np.testing.assert_array_equal(grafikler[0].axes[0].get_xticks(), [1, 2, 3, 4])
        np.testing.assert_array_equal(grafikler[0].axes[1].get_xticks(), [2, 3, 4])
    finally:
        for fig in grafikler:
            plt.close(fig)
