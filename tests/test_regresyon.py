from inspect import signature
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold

from src import regresyon
from src.bolme import bol
from src.veri import tur_ayir


@pytest.fixture
def reg_bolme(hasta_verisi):
    train_idx, test_idx = bol(hasta_verisi)
    hasta_verisi.loc[train_idx[:3], "totcst"] = [0, np.nan, -1]
    hasta_verisi.loc[test_idx[:3], "totcst"] = [np.nan, -1, 0]
    return hasta_verisi, train_idx, test_idx


@pytest.fixture
def reg_verisi(reg_bolme):
    return regresyon.X_y_hazirla(*reg_bolme)


@pytest.fixture
def reg_aramalar(reg_verisi):
    X_train, _, y_train, _ = reg_verisi
    sayisal, kategorik = tur_ayir(X_train, X_train.columns)
    tanimlar = regresyon.model_tanimlari(sayisal, kategorik, hizli=True)
    return regresyon.modelleri_sec(X_train, y_train, tanimlar, regresyon.cv_duzeni())


def test_hedef_log_ve_sifir_maliyet_suzulur(reg_bolme, reg_verisi):
    """Log hedef geçerli maliyetlerden hesaplanmalı ve X ile aynı satırlarda kalmalı."""
    df, train_idx, test_idx = reg_bolme
    X_train, X_test, y_train, y_test = reg_verisi
    for idx, X, y in [(train_idx, X_train, y_train), (test_idx, X_test, y_test)]:
        np.testing.assert_array_equal(X.index, idx[3:])
        assert X.index.equals(y.index)
        np.testing.assert_allclose(y, np.log1p(df.loc[idx[3:], "totcst"]))


def test_ayni_bolme_korunur(reg_bolme, reg_verisi):
    """Maliyet filtresi eğitim ve test arasında hasta taşımamalı."""
    _, train_idx, test_idx = reg_bolme
    X_train, X_test, _, _ = reg_verisi
    assert set(X_train.index).issubset(train_idx)
    assert set(X_test.index).issubset(test_idx)
    assert X_train.index.intersection(X_test.index).empty


def test_X_hedef_ve_sizinti_icermez(reg_verisi):
    """Yatış maliyeti, diğer sonuçlar ve maliyet türevleri özellik olmamalı."""
    X_train, X_test, _, _ = reg_verisi
    beklenen = ["age", "sex", "temp", "meanbp", "glucose"]
    assert X_train.columns.tolist() == X_test.columns.tolist() == beklenen


def test_baseline_egitim_ortalamasini_tahmin_eder(reg_verisi, reg_aramalar):
    """Baseline her test satırına eğitim log maliyet ortalamasını vermeli."""
    _, X_test, y_train, _ = reg_verisi
    tahmin = reg_aramalar["Baseline"].predict(X_test)
    np.testing.assert_allclose(tahmin, np.full(len(X_test), y_train.mean()))


def test_model_secimi_test_verisi_almaz(reg_aramalar):
    """Ayar seçimi bağımsız testi kullanmamalı ve katların eğitim skorlarını saklamalı."""
    assert tuple(signature(regresyon.modelleri_sec).parameters) == (
        "X_train", "y_train", "tanimlar", "cv",
    )
    for arama in reg_aramalar.values():
        assert "mean_train_score" in arama.cv_results_
        tablo = regresyon.arama_tablosu(arama)
        assert len(tablo) == 1
        for kaynak, sutun in [
            ("mean_train_score", "Eğitim RMSE (ort)"),
            ("mean_test_score", "CV RMSE (ort)"),
        ]:
            np.testing.assert_array_equal(tablo[sutun], (-arama.cv_results_[kaynak]).round(4))


def test_sonuc_tablosu_sutunlari_ve_yorum_bos(reg_verisi, reg_aramalar):
    """Her model için iki kümenin ölçütleri ve öğrenciye ayrılan yorum alanı görünmeli."""
    X_train, X_test, y_train, y_test = reg_verisi
    tablo = regresyon.degerlendir(reg_aramalar, X_train, y_train, X_test, y_test)
    assert tablo.columns.tolist() == [
        "Model", "Küme", "En iyi parametreler", "CV RMSE (ort ± std)", "MAE", "MSE", "RMSE",
        "R²", "MAPE ($, %)", "MAE ($)", "R² ($)", "Yorum",
    ]
    assert list(zip(tablo["Model"], tablo["Küme"])) == [
        (model, kume)
        for model in ("Baseline", "Ridge", "Random Forest")
        for kume in ("Eğitim", "Test")
    ]
    assert tablo["Yorum"].eq("").all()
    assert tablo["CV RMSE (ort ± std)"].map(lambda deger: float(deger.split(" ± ")[0]) > 0).all()


def test_mape_dolar_olceginde():
    """MAPE, log değerlerin oranı yerine gerçek dolar maliyetini payda almalı."""
    gercek = np.log1p([100.0, 200.0])
    tahmin = np.log1p([150.0, 150.0])
    beklenen = (50 / 100 + 50 / 200) / 2 * 100
    assert regresyon._metrikler(gercek, tahmin)["MAPE ($, %)"] == pytest.approx(beklenen)


@pytest.mark.parametrize("artiklar", [(0.2, 0.2), (-0.2, 0.2)])
def test_smearing_katsayisi_elle_hesapla_eslesir(artiklar):
    """Bilinen sabit tahmin, katsayıyı ve dolar geri dönüşümünü doğrudan denetlemeyi sağlar."""
    X_train = np.arange(10).reshape(-1, 1)
    y_train = 5.0 + np.tile(artiklar, 5)
    X_test = np.array([[10], [11]])
    y_test = np.array([5.1, 5.3])
    model = DummyRegressor(strategy="constant", constant=5.0).fit(X_train, y_train)
    aramalar = {ad: SimpleNamespace(best_estimator_=model) for ad in ("Ridge", "Random Forest")}

    tablo = regresyon.smearing_tablosu(aramalar, X_train, y_train, X_test, y_test, KFold(5))
    assert len(tablo) == 4
    s = (np.exp(artiklar[0]) + np.exp(artiklar[1])) / 2
    np.testing.assert_allclose(tablo["S"], s)
    assert tablo["S"].ge(1.0).all()
    naif = tablo["Dönüşüm"].eq("Naif (expm1)")
    assert naif.sum() == 2
    assert tablo["Dönüşüm"].eq("Smearing").sum() == 2
    np.testing.assert_allclose(tablo.loc[naif, "Ortalama tahmin ($)"], np.expm1(5.0))
    np.testing.assert_allclose(tablo.loc[~naif, "Ortalama tahmin ($)"], np.exp(5.0) * s - 1)
    np.testing.assert_allclose(tablo["Gerçek ortalama ($)"], np.expm1(y_test).mean())


def test_smearing_katsayisi_kat_disi_artiklari_kullanir():
    """Ayrık maliyetli katlar, tam eğitim tahminleri kullanılırsa farklı bir katsayı üretir."""
    X_train = np.arange(4).reshape(-1, 1)
    y_train = np.array([5.0, 5.0, 7.0, 7.0])
    X_test = np.array([[4], [5]])
    y_test = np.array([5.5, 6.5])
    model = DummyRegressor(strategy="mean").fit(X_train, y_train)
    aramalar = {ad: SimpleNamespace(best_estimator_=model) for ad in ("Ridge", "Random Forest")}

    tablo = regresyon.smearing_tablosu(aramalar, X_train, y_train, X_test, y_test, KFold(2))
    np.testing.assert_allclose(tablo["S"], (np.exp(-2.0) + np.exp(2.0)) / 2)


def test_grafikler_figure_dondurur(reg_verisi, reg_aramalar):
    """Defter iki test panelini ve özellik önemini Matplotlib figürleri olarak almalı."""
    _, X_test, _, y_test = reg_verisi
    grafikler = [
        regresyon.gercek_tahmin_grafigi(reg_aramalar, X_test, y_test),
        regresyon.artik_grafigi(reg_aramalar, X_test, y_test),
        regresyon.rf_onem_grafigi(reg_aramalar["Random Forest"]),
    ]
    try:
        assert all(isinstance(fig, Figure) for fig in grafikler)
        assert [len(fig.axes) for fig in grafikler] == [2, 2, 1]
    finally:
        for fig in grafikler:
            plt.close(fig)
