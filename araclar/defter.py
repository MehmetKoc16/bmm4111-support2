"""Ödev defterinin tek kaynağı ve yerel çalıştırıcısı."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from time import perf_counter

DEPO_KOKU = Path(__file__).resolve().parents[1]

HUCRELER = [
    ("md", """# BMM4111 Dönem Ödevi · SUPPORT2

Aynı hasta verisiyle hastane mortalitesi sınıflandırılır, maliyet tahmin edilir ve hastalar kümelenir. Bu bölüm veriyi tanır, ortak özellikleri belirler ve tüm görevler için tek bir bölme hazırlar."""),
    ("md", """## 1. Kurulum

Colab ortamında depo klonlanır. Yerelde defter depo kökünden açılır."""),
    ("code", """import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/MehmetKoc16/bmm4111-support2"
depo_koku = Path.cwd()
if "google.colab" in sys.modules:
    depo_koku = Path("/content") / "bmm4111-support2"
    if not depo_koku.is_dir():
        subprocess.run(["git", "clone", REPO_URL, str(depo_koku)], check=True)
    os.chdir(depo_koku)

if str(depo_koku) not in sys.path:
    sys.path.insert(0, str(depo_koku))

try:
    display
except NameError:
    display = print"""),
    ("md", """## 2. Veri yükleme ve ilk bakış

`veri_yukle` yerel CSV'yi okur veya UCI'den indirir. Boyut, tür dağılımı ve ilk beş satır gösterilir."""),
    ("code", """from src.veri import veri_yukle

df = veri_yukle()
print(f"Veri boyutu: {df.shape[0]} satır × {df.shape[1]} sütun")
display(df.dtypes.astype(str).value_counts().rename("sütun_adedi"))
display(df.head())"""),
    ("md", """## 3. Veri tanıma

`eksik_tablo` ve `eksik_orani_grafigi` tüm veriyi betimler. Sütun eleme kararı eğitim parçasıyla verilir."""),
    ("code", """from src.veri_tanima import (
    aykiri_ozet,
    eksik_orani_grafigi,
    eksik_tablo,
    kutu_grafigi,
    maliyet_histogrami,
    sinif_dagilimi,
    sinif_dagilimi_grafigi,
    tutarsizlik_kontrolleri,
)

display(eksik_tablo(df))
eksik_fig = eksik_orani_grafigi(df)"""),
    ("md", """`aykiri_ozet` ve `kutu_grafigi` 1,5 × IQR kuralıyla seçili sayısal sütunları inceler. Aykırı oranının paydası ilgili sütunun dolu kayıtlarıdır. `tutarsizlik_kontrolleri` yinelenen kayıtları, maliyet ve fizyoloji kontrollerini, kategori değerlerini ve adetlerini raporlar. Bu adımlar yalnızca betimleyicidir."""),
    ("code", """incelenen_sutunlar = ["age", "meanbp", "hrt", "totcst"]
display(aykiri_ozet(df, incelenen_sutunlar))
kutu_fig = kutu_grafigi(df, incelenen_sutunlar)
display(tutarsizlik_kontrolleri(df))"""),
    ("md", """`sinif_dagilimi` ve `sinif_dagilimi_grafigi` hastane mortalitesini özetler. `maliyet_histogrami` ham maliyet için dolu kayıtları, log hedef için pozitif kayıtları kullanır."""),
    ("code", """display(sinif_dagilimi(df))
sinif_fig = sinif_dagilimi_grafigi(df)
maliyet_fig = maliyet_histogrami(df)"""),
    ("md", """## 4. Görevler ve ortak özellikler

- **Hedefler** `hospdead` sınıflandırma, `log1p(totcst)` regresyon hedefidir. Kümeleme etiketsizdir. Ödev kuralı gereği `hospdead` ve `totcst` tüm görevlerin özelliklerinden çıkarılır. Regresyonda `regresyon_hedefi` her bölmede ayrı uygulanır ve yalnızca pozitif maliyetli satırları seçer.
- **Kimlik** `id` kayıt tanımlayıcısıdır.
- **Olay sonrası** `death`, `d.time`, `slos`, `sfdm2` ölüm, takip süresi, yatış süresi ve ikinci ay işlevselliği gibi sonradan öğrenilen bilgileri içerir.
- **Süreç içi şüpheli** `avtisst`, `dnr`, `dnrday` yatış sırasında oluşur ve tahmin anında bilinmeyebilir.
- **Maliyet türevleri** `totmcst` ve `charges` maliyetin başka ölçümleridir ve `totcst` ile sırasıyla r=0,95 ve r=0,87 korelasyon gösterir.

`ozellik_sutunlari` üç görev için ortak kümeyi oluşturur. `sizintili_ozellik_sutunlari` deney için yalnızca olay sonrası ve şüpheli süreç sütunlarını ekler."""),
    ("code", """from src.veri import ozellik_sutunlari, tur_ayir

ozellikler = ozellik_sutunlari(df)
print(f"Ortak özellik sayısı: {len(ozellikler)}")"""),
    ("md", """## 5. Ortak bölme ve ön işleme

`bol` %80 eğitim ve %20 test bölmesini `hospdead` ile tabakalı ve `SEED = 42` ile tekrarlanabilir biçimde kurar. `on_isleyici` yalnız eğitimde fit edilir. `%40` eşiğini aşan sütunları `EksikSutunAtici` seçer. Doldurma, ölçekleme ve kategori kodlama da eğitimde öğrenilir."""),
    ("code", """from src.bolme import bol
from src.on_isleme import on_isleyici
from src.veri import SINIF_HEDEF

train_idx, test_idx = bol(df)
train = df.loc[train_idx]
test = df.loc[test_idx]
for ad, parca in [("Eğitim", train), ("Test", test)]:
    print(f"{ad}: {parca.shape}, hospdead=1 oranı %{100 * parca[SINIF_HEDEF].mean():.2f}")

sayisal, kategorik = tur_ayir(train, ozellikler)
on_isleme = on_isleyici(sayisal, kategorik)
X_train = on_isleme.fit_transform(train[ozellikler])
X_test = on_isleme.transform(test[ozellikler])
atici = on_isleme.named_steps["eksik_sutun_atici"]
print("Eğitimde %40'tan fazla eksik olduğu için atılan sütunlar:", atici.atilan_sutunlar_)
print(f"Ön işleme sonrası eğitim boyutu {X_train.shape}, test boyutu {X_test.shape}")"""),
    ("md", """## 6. Sınıflandırma

Sonraki adımda."""),
    ("md", """## 7. Regresyon

Sonraki adımda."""),
    ("md", """## 8. Kümeleme

Sonraki adımda."""),
    ("md", """## 9. Sızıntı deneyi

Sonraki adımda."""),
]


def yaz(yol=DEPO_KOKU / "odev.ipynb"):
    """Hücre kaynağından nbformat 4.5 uyumlu defteri yazar."""
    hucreler = []
    for no, (tur, kaynak) in enumerate(HUCRELER, start=1):
        hucre = {
            "cell_type": "code" if tur == "code" else "markdown",
            "id": f"hucre-{no:02d}",
            "metadata": {},
            "source": kaynak.splitlines(keepends=True),
        }
        if tur == "code":
            hucre.update(execution_count=None, outputs=[])
        hucreler.append(hucre)

    defter = {
        "cells": hucreler,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    Path(yol).write_text(json.dumps(defter, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def calistir():
    """Kod hücrelerini aynı ad alanında çalıştırır ve figürleri PNG olarak yazar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.chdir(DEPO_KOKU)
    cikti_dizini = DEPO_KOKU / "ciktilar"
    cikti_dizini.mkdir(exist_ok=True)
    ad_alani = {"__name__": "__main__"}
    sekil_no = 0
    for no, (tur, kaynak) in enumerate(HUCRELER, start=1):
        if tur != "code":
            continue
        baslangic = perf_counter()
        try:
            exec(compile(kaynak, f"<defter hücre {no}>", "exec"), ad_alani)
            for numara in plt.get_fignums():
                sekil_no += 1
                fig = plt.figure(numara)
                fig.savefig(cikti_dizini / f"sekil_{sekil_no:02d}.png", dpi=150)
                plt.close(fig)
        except Exception:
            print(f"[hücre {no}] hata", file=sys.stderr, flush=True)
            traceback.print_exc()
            return 1
        print(f"[hücre {no}] tamam ({perf_counter() - baslangic:.2f} sn)", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("komut", choices=("yaz", "calistir"))
    if parser.parse_args().komut == "yaz":
        yaz()
        return 0
    return calistir()


if __name__ == "__main__":
    sys.exit(main())
