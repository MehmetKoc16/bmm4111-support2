import numpy as np

from src.bolme import bol
from src.veri import SINIF_HEDEF


def test_bolme_stratified_oranlari_korur(hasta_verisi):
    """Azınlık sınıfı iki parçada da benzer oranda temsil edilmelidir."""
    train_idx, test_idx = bol(hasta_verisi)
    assert len(test_idx) == 20
    assert len(train_idx) == 80
    train_orani = hasta_verisi.loc[train_idx, SINIF_HEDEF].mean()
    test_orani = hasta_verisi.loc[test_idx, SINIF_HEDEF].mean()
    assert abs(train_orani - test_orani) < 0.02


def test_bolme_tekrar_uretilebilir(hasta_verisi):
    """Sabit tohum sonraki görevlerin aynı satırlar üzerinde karşılaştırılmasını sağlar."""
    ilk_train, ilk_test = bol(hasta_verisi)
    yeni_train, yeni_test = bol(hasta_verisi)
    np.testing.assert_array_equal(ilk_train, yeni_train)
    np.testing.assert_array_equal(ilk_test, yeni_test)


def test_bolme_kesisimsiz(hasta_verisi):
    """Her hasta yalnızca bir parçada bulunmalı ve bütün kayıtlar bölmeye katılmalıdır."""
    train_idx, test_idx = bol(hasta_verisi)
    assert set(train_idx).isdisjoint(test_idx)
    assert set(train_idx) | set(test_idx) == set(hasta_verisi.index)
