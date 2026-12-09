from src import regresyon, siniflandirma
from src.bolme import bol
from src.ek_deneyler import eksiklik_gostergesi_deneyi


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
