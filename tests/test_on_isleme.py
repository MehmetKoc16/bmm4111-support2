import numpy as np
import pandas as pd
import pytest

from src.on_isleme import EksikSutunAtici, on_isleyici


def test_eksik_atici_oranlari_yalniz_trainden_ogrenir():
    """Dolu test sütunu eğitimdeki eleme kararını değiştirmemeli, seçici kalan sütunla çalışmalıdır."""
    train = pd.DataFrame({
        "cok_eksik": [np.nan] * 5 + [1.0] * 5,
        "az_eksik": [np.nan] + [2.0] * 9,
    })
    test = pd.DataFrame({"cok_eksik": [3.0] * 10, "az_eksik": [4.0] * 10})
    atici = EksikSutunAtici().fit(train)
    assert atici.eksik_oranlari_.to_dict() == pytest.approx({"cok_eksik": 0.5, "az_eksik": 0.1})
    assert atici.atilan_sutunlar_ == ["cok_eksik"]
    assert atici.get_feature_names_out(train.columns).tolist() == ["az_eksik"]
    assert atici.transform(test).equals(test[["az_eksik"]])

    isleyici = on_isleyici(["cok_eksik", "az_eksik"], [], olcekle=False).fit(train)
    assert isleyici.get_feature_names_out().tolist() == ["sayisal__az_eksik"]
    np.testing.assert_allclose(isleyici.transform(test), test[["az_eksik"]])


def test_imputer_medyani_train_medyani():
    """Testteki büyük değerler doldurma istatistiğine sızarsa medyan değişir."""
    train = pd.DataFrame({"age": [1.0, 3.0, np.nan]})
    test = pd.DataFrame({"age": [101.0, 103.0, np.nan]})
    isleyici = on_isleyici(["age"], [], olcekle=False).fit(train)
    sayisal = isleyici.named_steps["sutun_donusturucu"].named_transformers_["sayisal"]
    medyan = sayisal.named_steps["imputer"].statistics_[0]
    assert medyan == train["age"].median()
    assert medyan != pd.concat([train, test])["age"].median()
    assert isleyici.transform(test)[-1, 0] == medyan


def test_bilinmeyen_kategori_hata_vermez():
    """Eğitimde görülmeyen kategori testte çıktı boyutunu değiştirmemelidir."""
    train = pd.DataFrame({"race": ["a", "b", "a"]})
    test = pd.DataFrame({"race": ["c"]})
    isleyici = on_isleyici([], ["race"]).fit(train)
    sonuc = isleyici.transform(test)
    np.testing.assert_array_equal(sonuc, [[0.0, 0.0]])


def test_eksiklik_gostergesi_varsayilan_ciktiyi_korur():
    """Kapalı ayar, eski medyan doldurma ve sütun adlarını korumalı."""
    train = pd.DataFrame({"age": [1.0, np.nan, 3.0]})
    varsayilan = on_isleyici(["age"], [], olcekle=False).fit(train)
    kapali = on_isleyici(["age"], [], olcekle=False, eksik_gostergesi=False).fit(train)
    beklenen = [[1.0], [2.0], [3.0]]
    for isleyici in (varsayilan, kapali):
        assert isleyici.get_feature_names_out().tolist() == ["sayisal__age"]
        np.testing.assert_array_equal(isleyici.transform(train), beklenen)


def test_eksiklik_gostergesi_kalan_eksik_sayisal_sutunlara_eklenir():
    """Her kalan eksik sayısal sütun bir gösterge üretmeli ve dolu sütunlar gösterge almamalı."""
    train = pd.DataFrame({
        "num.co": [np.nan, 2.0, 3.0, 4.0],
        "pafi": [1.0, np.nan, 3.0, 4.0],
        "age": [1.0, 2.0, 3.0, 4.0],
        "atilan": [np.nan, np.nan, 3.0, 4.0],
        "race": ["a", "b", np.nan, "a"],
    })
    sayisal = ["num.co", "pafi", "age", "atilan"]
    isleyici = on_isleyici(sayisal, ["race"], olcekle=False, eksik_gostergesi=True).fit(train)
    adlar = isleyici.get_feature_names_out()
    gosterge = np.array(["missingindicator" in ad for ad in adlar])
    assert adlar[gosterge].tolist() == ["sayisal__missingindicator_num.co", "sayisal__missingindicator_pafi"]
    np.testing.assert_array_equal(isleyici.transform(train)[:, gosterge], train[["num.co", "pafi"]].isna())
