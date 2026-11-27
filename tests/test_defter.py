import json

from araclar.defter import DEPO_KOKU, HUCRELER, yaz


def test_defter_kod_hucreleri_derlenir():
    """Yerel çalıştırıcı IPython sihir komutları olmadan her hücreyi derleyebilmelidir."""
    for no, (tur, kaynak) in enumerate(HUCRELER, start=1):
        if tur == "code":
            assert all(not satir.lstrip().startswith("!") for satir in kaynak.splitlines())
            compile(kaynak, f"<defter hücre {no}>", "exec")


def test_defter_yaz_gecerli_json(tmp_path):
    """Colab ve Jupyter için defter geçerli JSON olmalı ve hücre kaynağıyla eşleşmelidir."""
    yol = tmp_path / "odev.ipynb"
    yaz(yol)
    with yol.open(encoding="utf-8") as dosya:
        defter = json.load(dosya)
    assert defter["nbformat"] == 4
    assert defter["nbformat_minor"] == 5
    assert len(defter["cells"]) == len(HUCRELER)
    assert len({hucre["id"] for hucre in defter["cells"]}) == len(HUCRELER)
    for hucre, (tur, kaynak) in zip(defter["cells"], HUCRELER):
        assert hucre["cell_type"] == ("markdown" if tur == "md" else "code")
        assert "".join(hucre["source"]) == kaynak
    with (DEPO_KOKU / "odev.ipynb").open(encoding="utf-8") as dosya:
        assert json.load(dosya) == defter
