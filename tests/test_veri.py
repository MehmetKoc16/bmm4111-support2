import numpy as np
import pandas as pd
import pytest
import requests

from src.veri import (
    KIMLIK,
    MALIYET_TUREVLERI,
    OLAY_SONRASI,
    REG_HEDEF,
    SINIF_HEDEF,
    SUREC_ICI_SUPHELI,
    ozellik_sutunlari,
    regresyon_hedefi,
    sizintili_ozellik_sutunlari,
    veri_yukle,
)


def test_hedefler_ve_sizinti_ozelliklerde_yok(hasta_verisi):
    """Hedefler ve sızıntılı alanlar ortak özelliklere girerse model değerlendirmesi bozulur."""
    yasak = {
        "hospdead", "totcst", "id", "death", "d.time", "slos", "sfdm2",
        "avtisst", "dnr", "dnrday", "totmcst", "charges",
    }
    assert set(ozellik_sutunlari(hasta_verisi)).isdisjoint(yasak)
    assert ozellik_sutunlari(hasta_verisi) == [sutun for sutun in hasta_verisi if sutun not in yasak]


def test_sizintili_kume_yalniz_sizinti_ekler(hasta_verisi):
    """Sızıntı deneyinin farkı yalnızca sonradan öğrenilen iki sütun grubundan gelmelidir."""
    ortak = ozellik_sutunlari(hasta_verisi)
    deney = sizintili_ozellik_sutunlari(hasta_verisi)
    assert deney == ortak + OLAY_SONRASI + SUREC_ICI_SUPHELI
    assert set(deney).isdisjoint(KIMLIK + MALIYET_TUREVLERI + [SINIF_HEDEF, REG_HEDEF])


def test_regresyon_hedefi_gecersizleri_atar_ve_log_alir():
    """Maliyet filtresi geçerli kayıtların indeksini korumalı ve girdiyi değiştirmemelidir."""
    df = pd.DataFrame({REG_HEDEF: [np.nan, 0.0, -4.0, 1.0, 99.0]}, index=[20, 21, 22, 23, 24])
    once = df.copy()
    maske, hedef = regresyon_hedefi(df)
    assert maske.index.equals(df.index)
    assert maske.tolist() == [False, False, False, True, True]
    assert hedef.index.tolist() == [23, 24]
    np.testing.assert_allclose(hedef, np.log1p([1.0, 99.0]))
    pd.testing.assert_frame_equal(df, once)


def test_veri_yukle_dosya_varsa_indirmez(tmp_path, monkeypatch):
    """Yerel CSV varken yükleme ağ bağlantısı gerektirmemelidir."""
    def ag_yasak(*args, **kwargs):
        raise AssertionError("Yerel CSV varken HTTP isteği yapıldı.")

    monkeypatch.setattr(requests, "get", ag_yasak)
    yol = tmp_path / "support2.csv"
    df = pd.DataFrame({"hospdead": [0, 1], "totcst": [100.0, 200.0]})
    df.to_csv(yol, index=False)
    pd.testing.assert_frame_equal(veri_yukle(yol), df)


def test_veri_yukle_hatali_uci_icerigini_kaydetmez(tmp_path, monkeypatch):
    """UCI beklenen SUPPORT2 başlığını döndürmezse önbellek oluşmamalıdır."""
    class Yanit:
        def __init__(self, content=b""):
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"data_url": "https://ornek.test/support2.csv"}}

    yanitlar = iter([Yanit(), Yanit(b"not_a_support2_file\n1,2\n")])
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: next(yanitlar))
    yol = tmp_path / "alt" / "support2.csv"

    with pytest.raises(RuntimeError, match="UCI'den gelen dosya beklenen SUPPORT2 CSV'si değil"):
        veri_yukle(yol)

    assert not yol.exists()


def test_veri_yukle_dogrulanmis_uci_csvsini_kaydeder(tmp_path, monkeypatch):
    """Beklenen başlıklı küçük CSV önbelleğe yazılıp DataFrame olarak dönmelidir."""
    class Yanit:
        def __init__(self, content=b""):
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"data_url": "https://ornek.test/support2.csv"}}

    csv = b"hospdead,totcst,age\n0,100,60\n1,200,70\n"
    yanitlar = iter([Yanit(), Yanit(csv)])
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: next(yanitlar))
    yol = tmp_path / "alt" / "support2.csv"

    sonuc = veri_yukle(yol)

    assert yol.read_bytes() == csv
    pd.testing.assert_frame_equal(
        sonuc,
        pd.DataFrame({"hospdead": [0, 1], "totcst": [100, 200], "age": [60, 70]}),
    )
