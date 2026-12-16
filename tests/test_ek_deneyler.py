import numpy as np
import pandas as pd
import pytest

from src import regresyon, siniflandirma
from src.bolme import bol
from src.ek_deneyler import (
    bolme_duyarliligi_deneyi,
    eksiklik_gostergesi_deneyi,
    sosyal_sutun_deneyi,
)
from src.veri import SEED


def test_eksiklik_deneyi_gostergeli_ve_gostergesiz_cv_ozetlerini_verir(hasta_verisi):
    """Sabit modellerin CV özetleri, yalnız gösterge açıkken üretilen ek sütunlarla eşleşmeli."""
    train_idx, _ = bol(hasta_verisi)
    hasta_verisi.loc[train_idx[:3], "temp"] = float("nan")
    hasta_verisi.loc[train_idx[:2], "totcst"] = [0, float("nan")]
    tablo = eksiklik_gostergesi_deneyi(
        hasta_verisi, train_idx, siniflandirma.cv_duzeni(), regresyon.cv_duzeni(), hizli=True,
    )

    assert tablo.columns.tolist() == [
        "Ön işleme", "Sınıflandırma CV F1 (ort ± std)", "Sınıflandırma CV ROC AUC (ort ± std)",
        "Regresyon CV RMSE (ort ± std)", "Gösterge sütunu sayısı",
    ]
    assert tablo["Ön işleme"].tolist() == ["Gösterge yok", "Eksiklik göstergesi"]
    assert tablo.loc[0, "Gösterge sütunu sayısı"] == 0
    assert tablo.loc[1, "Gösterge sütunu sayısı"] > 0


def test_sosyal_sutun_deneyi_egitim_cv_senaryolarini_ve_test_yalitimini_korur(hasta_verisi):
    """NEDEN: Ölçüm, test kümesini kullanmadan yalnız eğitim CV'sinde yapılmalı."""
    train_idx, test_idx = bol(hasta_verisi)
    for no, sutun in enumerate(("edu", "income", "race")):
        hasta_verisi[sutun] = (np.arange(len(hasta_verisi)) + no) % (4 + no)

    args = (train_idx, siniflandirma.cv_duzeni(), regresyon.cv_duzeni())
    ilk = sosyal_sutun_deneyi(hasta_verisi, *args, hizli=True)
    hasta_verisi.loc[test_idx, ["edu", "income", "race"]] = -999
    ikinci = sosyal_sutun_deneyi(hasta_verisi, *args, hizli=True)

    assert ilk.columns.tolist() == [
        "Sütunlar", "Özellik sayısı", "Sınıflandırma CV F1 (ort ± std)",
        "Sınıflandırma CV ROC AUC (ort ± std)", "Regresyon CV RMSE (ort ± std)",
    ]
    assert ilk["Sütunlar"].tolist() == ["Tüm sütunlar", "edu, income yok", "edu, income, race yok"]
    assert (ilk["Özellik sayısı"].iloc[0] - ilk["Özellik sayısı"]).tolist() == [0, 2, 3]
    pd.testing.assert_frame_equal(ilk, ikinci)


def test_bolme_duyarliligi_ana_bolmeyi_ozetlerden_ayri_tutar(hasta_verisi):
    """Ana bölme ortalamaya karışırsa karşılaştırma kendi sonucunu doğrulamış olur."""
    once = hasta_verisi.copy()
    ilk = bolme_duyarliligi_deneyi(hasta_verisi, tohumlar=(0, 1), hizli=True)

    assert ilk.columns.tolist() == [
        "Model", "Ana bölme test F1", "Bölme sayısı", "Test F1 (ort ± std)",
        "Test F1 (en az)", "Test F1 (en çok)", "Test ROC AUC (ort ± std)",
    ]
    assert ilk["Model"].tolist() == ["ANN", "Random Forest"]
    assert ilk["Bölme sayısı"].tolist() == [2, 2]
    assert (ilk["Test F1 (en az)"] <= ilk["Test F1 (en çok)"]).all()
    pd.testing.assert_frame_equal(
        ilk, bolme_duyarliligi_deneyi(hasta_verisi, tohumlar=(0, 1), hizli=True),
    )
    pd.testing.assert_frame_equal(hasta_verisi, once)
    with pytest.raises(ValueError, match="Ana bölmenin tohumu"):
        bolme_duyarliligi_deneyi(hasta_verisi, tohumlar=(0, SEED), hizli=True)
