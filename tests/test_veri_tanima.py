import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.veri_tanima import (
    aykiri_ozet,
    eksik_orani_grafigi,
    eksik_tablo,
    kutu_grafigi,
    maliyet_histogrami,
    sinif_dagilimi,
    sinif_dagilimi_grafigi,
    tutarsizlik_kontrolleri,
)


def test_veri_tanima_fonksiyonlari_calisir(hasta_verisi, monkeypatch):
    """Betimleyici kontroller kayıtları değiştirmemeli ve figürler dosya oluşturmamalıdır."""
    def kayit_yasak(*args, **kwargs):
        raise AssertionError("Grafik fonksiyonu figürü kaydetti.")

    monkeypatch.setattr(Figure, "savefig", kayit_yasak)
    once = hasta_verisi.copy()
    eksikler = eksik_tablo(hasta_verisi)
    assert eksikler["oran"].is_monotonic_decreasing
    assert eksikler.iloc[0]["sütun"] == "glucose"
    assert eksikler.iloc[0]["eksik_adet"] == 50
    ozet = aykiri_ozet(hasta_verisi, ["age", "temp"])
    assert ozet.set_index("sütun").loc["age", "aykırı_adet"] == 1
    kontroller = tutarsizlik_kontrolleri(hasta_verisi)
    assert not kontroller.empty
    assert kontroller.loc[kontroller["sütun"] == "age", "adet"].item() == 1
    assert sinif_dagilimi(hasta_verisi).loc[1, "oran"] == 0.25

    try:
        for grafik in (
            eksik_orani_grafigi(hasta_verisi),
            kutu_grafigi(hasta_verisi, ["age", "temp"]),
            maliyet_histogrami(hasta_verisi),
            sinif_dagilimi_grafigi(hasta_verisi),
        ):
            assert isinstance(grafik, Figure)
    finally:
        plt.close("all")
    pd.testing.assert_frame_equal(hasta_verisi, once)


def test_yinelenen_satir_sayimi_idyi_disarida_birakir():
    """Benzersiz hasta kimliği, içeriği aynı olan kayıtların sayılmasını engellememeli."""
    df = pd.DataFrame({"id": [100, 101], "age": [60, 60], "hospdead": [0, 0]})
    kontroller = tutarsizlik_kontrolleri(df).set_index("kontrol")
    assert kontroller.loc["Yinelenen satır (id hariç, ilk kayıt hariç)", "adet"] == 1


def test_sifir_yasamsal_bulgular_tutarsizlik_olarak_raporlanir():
    """Yalnız negatif değerleri aramak, 0 yazılmış nabız ve solunumu gözden kaçırır."""
    df = pd.DataFrame({"hrt": [0, 80, None], "resp": [0, 0, 18], "meanbp": [0, 70, 90]})
    kontroller = tutarsizlik_kontrolleri(df).set_index("sütun")
    assert kontroller.loc[["hrt", "resp", "meanbp"], "adet"].tolist() == [1, 2, 1]
