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
