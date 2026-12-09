from inspect import signature

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.bolme import bol
from src.siniflandirma import (
    X_y_hazirla,
    _metrikler,
    cv_duzeni,
    degerlendir,
    esik_ayari,
    karmasiklik_matrisleri,
    model_tanimlari,
    modelleri_sec,
    roc_egrisi,
)
from src.veri import temizle, tur_ayir


@pytest.fixture
def sinif_verisi(hasta_verisi):
    # Beş kat ve ANN iç doğrulaması için eğitimde her sınıftan en az 25 kayıt kalır.
    hasta_verisi.loc[hasta_verisi.index % 5 == 1, "hospdead"] = 1
    return X_y_hazirla(hasta_verisi, *bol(hasta_verisi))


@pytest.fixture
def aramalar(sinif_verisi):
    X_train, _, y_train, _ = sinif_verisi
    sayisal, kategorik = tur_ayir(X_train, X_train.columns)
    return modelleri_sec(X_train, y_train, model_tanimlari(sayisal, kategorik, hizli=True), cv_duzeni())


def test_temizle_sifir_tansiyonu_eksik_yapar():
    """Geçersiz tansiyonlar kopyada eksik olmalı ve ham kayıtlar korunmalı."""
    df = pd.DataFrame({"meanbp": [0.0, -3.0, np.nan, 85.0], "hospdead": [0, 1, 0, 1]})
    once = df.copy()
    temiz, degisen = temizle(df)
    assert degisen == 2
    assert temiz["meanbp"].isna().tolist() == [True, True, True, False]
    assert temiz.loc[3, "meanbp"] == 85.0
    pd.testing.assert_series_equal(temiz["hospdead"], once["hospdead"])
    pd.testing.assert_frame_equal(df, once)


def test_X_hedef_ve_sizinti_icermez(sinif_verisi):
    """Özelliklere hedefler ve sonradan edinilen bilgiler dahil edilmemeli."""
    X_train, X_test, y_train, y_test = sinif_verisi
    beklenen = ["age", "sex", "temp", "meanbp", "glucose"]
    assert X_train.columns.tolist() == X_test.columns.tolist() == beklenen
    assert y_train.name == y_test.name == "hospdead"
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    assert X_train.index.intersection(X_test.index).empty


def test_baseline_en_sik_sinifi_tahmin_eder(sinif_verisi, aramalar):
    """Baseline, özelliklerden bağımsız olarak eğitimdeki çoğunluğu tahmin etmeli."""
    _, X_test, y_train, _ = sinif_verisi
    tahmin = aramalar["Baseline"].predict(X_test)
    np.testing.assert_array_equal(tahmin, np.full(len(X_test), y_train.mode().iat[0]))


def test_model_secimi_test_verisi_almaz(aramalar):
    """Arama test verisini alamamalı ve her aday için kat eğitim skorlarını saklamalı."""
    assert tuple(signature(modelleri_sec).parameters) == ("X_train", "y_train", "tanimlar", "cv")
    assert all("mean_train_score" in arama.cv_results_ for arama in aramalar.values())


def test_sonuc_tablosu_sutunlari_ve_yorum_bos(sinif_verisi, aramalar):
    """Son değerlendirme istenen ölçütleri vermeli ve yorum alanını öğrenciye bırakmalı."""
    X_train, X_test, y_train, y_test = sinif_verisi
    tablo = degerlendir(aramalar, X_train, y_train, X_test, y_test)
    assert tablo.columns.tolist() == [
        "Model", "En iyi parametreler", "CV F1 (ort ± std)", "Eğitim F1", "Test F1",
        "Test Accuracy", "Test Precision", "Test Recall", "Test macro F1",
        "Test ROC AUC", "Test Specificity", "Yorum",
    ]
    assert tablo["Model"].tolist() == ["Baseline", "ANN", "Random Forest"]
    assert tablo["Yorum"].eq("").all()
    assert tablo.loc[0, "Test Precision"] == tablo.loc[0, "Test Recall"] == tablo.loc[0, "Test F1"] == 0
    assert tablo.loc[0, "Test ROC AUC"] == 0.5
    assert tablo.loc[0, "Test Specificity"] == 1.0


def test_specificity_yasayanlarin_dogru_taninma_oranidir():
    """Ölçüt, doğru negatifleri gerçek negatiflerin sayısına bölmeli."""
    y = [0, 0, 0, 1, 1]
    tahmin = [0, 1, 0, 1, 1]
    assert _metrikler(y, tahmin)["Specificity"] == pytest.approx(2 / 3)


def test_ayni_seed_ayni_cv_skoru(sinif_verisi, aramalar):
    """Sabit tohumla aynı katlar ve model ayarları aynı CV skorlarını üretmeli."""
    X_train, _, y_train, _ = sinif_verisi
    sayisal, kategorik = tur_ayir(X_train, X_train.columns)
    tekrar = modelleri_sec(
        X_train, y_train, model_tanimlari(sayisal, kategorik, hizli=True), cv_duzeni(),
    )
    for ad, arama in aramalar.items():
        np.testing.assert_array_equal(tekrar[ad].cv_results_["mean_test_score"],
                                      arama.cv_results_["mean_test_score"])


def test_karmasiklik_matrisi_figure_dondurur(sinif_verisi, aramalar):
    """Yerel defter çalıştırıcısının iki matrisi birlikte kaydedebileceği bir figür üretilmeli."""
    _, X_test, _, y_test = sinif_verisi
    fig = karmasiklik_matrisleri(aramalar, X_test, y_test)
    try:
        assert isinstance(fig, Figure)
        assert [eksen.get_title() for eksen in fig.axes] == ["ANN", "Random Forest"]
        for eksen in fig.axes:
            assert [etiket.get_text() for etiket in eksen.get_xticklabels()] == ["Yaşadı (0)", "Öldü (1)"]
    finally:
        plt.close(fig)


def test_roc_egrisi_iki_modeli_ve_karar_noktalarini_gosterir(sinif_verisi, aramalar):
    """ROC figürü iki modelin eğrilerini ve mevcut kararlarını aynı eksende karşılaştırmalı."""
    _, X_test, _, y_test = sinif_verisi
    fig = roc_egrisi(aramalar, X_test, y_test)
    try:
        assert isinstance(fig, Figure)
        eksen, = fig.axes
        assert len(eksen.lines) == 3
        assert eksen.lines[-1].get_linestyle() == "--"
        for ad, nokta in zip(("ANN", "Random Forest"), eksen.collections, strict=True):
            tahmin = aramalar[ad].best_estimator_.predict(X_test)
            fpr = np.mean(tahmin[y_test == 0] == 1)
            tpr = np.mean(tahmin[y_test == 1] == 1)
            np.testing.assert_allclose(nokta.get_offsets(), [[fpr, tpr]])
    finally:
        plt.close(fig)


def test_esik_tablosu_test_etiketlerinden_bagimsizdir(sinif_verisi, aramalar):
    """Her modelin iki eşiği gösterilmeli ve test etiketleri CV seçimini değiştirmemeli."""
    X_train, X_test, y_train, y_test = sinif_verisi
    cv = cv_duzeni()
    tablo = esik_ayari(aramalar, X_train, y_train, X_test, y_test, cv)
    assert isinstance(tablo, pd.DataFrame)
    assert list(zip(tablo["Model"], tablo.index)) == [
        (ad, yontem)
        for ad in ("ANN", "Random Forest")
        for yontem in ("0,5 eşik", "CV ile seçilen eşik")
    ]
    assert tablo["Eşik"].between(0, 1, inclusive="neither").all()
    assert tablo.loc["0,5 eşik", "Eşik"].eq(0.5).all()

    ters = esik_ayari(aramalar, X_train, y_train, X_test, 1 - y_test, cv)
    pd.testing.assert_series_equal(tablo["Eşik"], ters["Eşik"])
    pd.testing.assert_series_equal(tablo["CV F1"], ters["CV F1"])
