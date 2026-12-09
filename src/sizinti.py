"""SUPPORT2 için veri sızıntısı deneyleri."""

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from . import regresyon, siniflandirma, veri
from .on_isleme import on_isleyici
from .veri import SEED, SINIF_HEDEF

SURV_TAHMINLERI = ["surv2m", "surv6m"]
HEKIM_TAHMINLERI = ["prg2m", "prg6m"]
MODEL_TAHMINLERI = SURV_TAHMINLERI + HEKIM_TAHMINLERI


def _senaryolar(df, ek_senaryo, ek_sutunlar):
    ortak = veri.ozellik_sutunlari(df)
    return {
        "Sızıntısız (ortak X)": ortak,
        "+ süreç içi (avtisst, dnr, dnrday)": ortak + [
            sutun for sutun in veri.SUREC_ICI_SUPHELI if sutun in df.columns
        ],
        "+ olay sonrası (death, d.time, slos, sfdm2)": ortak + [
            sutun for sutun in veri.OLAY_SONRASI if sutun in df.columns
        ],
        ek_senaryo: ek_sutunlar,
        "Ortak X − surv2m/surv6m": [sutun for sutun in ortak if sutun not in SURV_TAHMINLERI],
        "Ortak X − prg2m/prg6m": [sutun for sutun in ortak if sutun not in HEKIM_TAHMINLERI],
        "Ortak X − surv/prg": [sutun for sutun in ortak if sutun not in MODEL_TAHMINLERI],
    }


def siniflandirma_senaryolari(df):
    """Süreç içi ve olay sonrası sütunları ayrı ayrı ve birlikte ekler."""
    return _senaryolar(
        df, "+ süreç içi + olay sonrası", veri.sizintili_ozellik_sutunlari(df),
    )


def regresyon_senaryolari(df):
    """Süreç içi, olay sonrası ve maliyet türevi sütunları ayrı ayrı ekler."""
    maliyet_sutunlari = veri.ozellik_sutunlari(df) + [
        sutun for sutun in veri.MALIYET_TUREVLERI if sutun in df.columns
    ]
    return _senaryolar(df, "+ maliyet türevleri (totmcst, charges)", maliyet_sutunlari)


def _skor_ozeti(skorlar, ddof=0):
    return f"{skorlar.mean():.4f} ± {skorlar.std(ddof=ddof):.4f}"


def _sinif_test_skorlari(model, X_test, y_test):
    return {
        "Test F1": f1_score(y_test, model.predict(X_test), zero_division=0),
        "Test ROC AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }


def _sinif_modeli(sayisal, kategorik, n_agac):
    return Pipeline([
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
        ("model", RandomForestClassifier(
            n_estimators=n_agac,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=1,
            random_state=SEED,
        )),
    ])


def _reg_modeli(sayisal, kategorik, n_agac):
    return Pipeline([
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
        ("model", RandomForestRegressor(
            n_estimators=n_agac,
            max_features=0.33,
            min_samples_leaf=5,
            n_jobs=1,
            random_state=SEED,
        )),
    ])


def siniflandirma_sizinti_tablosu(df, train_idx, test_idx, senaryolar, hizli=False):
    """Sabit Random Forest ile eğitim CV ve test sınıflandırma skorlarını ölçer."""
    egitim, test = df.loc[train_idx], df.loc[test_idx]
    y_train, y_test = egitim[SINIF_HEDEF], test[SINIF_HEDEF]
    cv = siniflandirma.cv_duzeni()
    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, sutunlar in senaryolar.items():
            sayisal, kategorik = veri.tur_ayir(egitim, sutunlar)
            X_train, X_test = egitim.loc[:, sutunlar], test.loc[:, sutunlar]
            model = _sinif_modeli(sayisal, kategorik, 10 if hizli else 200)
            cv_skorlari = cross_validate(
                model, X_train, y_train, cv=cv, scoring="f1", n_jobs=2, error_score="raise",
            )["test_score"]
            model.set_params(model__n_jobs=2).fit(X_train, y_train)
            satirlar.append({
                "Senaryo": ad,
                "Sütun sayısı": len(sutunlar),
                "CV F1 (ort ± std)": _skor_ozeti(cv_skorlari),
                **_sinif_test_skorlari(model, X_test, y_test),
            })
    return pd.DataFrame(satirlar)


def regresyon_sizinti_tablosu(df, train_idx, test_idx, senaryolar, hizli=False):
    """Sabit Random Forest ile log1p maliyetin eğitim CV ve test skorlarını ölçer."""
    egitim, test = df.loc[train_idx], df.loc[test_idx]
    egitim_maskesi, y_train = veri.regresyon_hedefi(egitim)
    test_maskesi, y_test = veri.regresyon_hedefi(test)
    cv = regresyon.cv_duzeni()
    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, sutunlar in senaryolar.items():
            sayisal, kategorik = veri.tur_ayir(egitim, sutunlar)
            X_train = egitim.loc[egitim_maskesi, sutunlar]
            X_test = test.loc[test_maskesi, sutunlar]
            model = _reg_modeli(sayisal, kategorik, 10 if hizli else 200)
            cv_skorlari = cross_validate(
                model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error",
                n_jobs=2, error_score="raise",
            )["test_score"]
            model.set_params(model__n_jobs=2).fit(X_train, y_train)
            tahmin = model.predict(X_test)
            satirlar.append({
                "Senaryo": ad,
                "Sütun sayısı": len(sutunlar),
                "CV RMSE (ort ± std)": _skor_ozeti(-cv_skorlari),
                "Test RMSE": root_mean_squared_error(y_test, tahmin),
                "Test R²": r2_score(y_test, tahmin),
            })
    return pd.DataFrame(satirlar)


def tek_tek_ekleme_tablosu(df, train_idx, test_idx, hizli=False):
    """Ortak X'e bir sütun ekleyerek sabit RF'lerin test skorlarını ölçer."""
    egitim, test = df.loc[train_idx], df.loc[test_idx]
    y_sinif_train, y_sinif_test = egitim[SINIF_HEDEF], test[SINIF_HEDEF]
    egitim_maskesi, y_reg_train = veri.regresyon_hedefi(egitim)
    test_maskesi, y_reg_test = veri.regresyon_hedefi(test)
    ortak = veri.ozellik_sutunlari(df)
    gruplar = (
        ("olay sonrası", veri.OLAY_SONRASI),
        ("süreç içi", veri.SUREC_ICI_SUPHELI),
        ("maliyet türevi", veri.MALIYET_TUREVLERI),
    )
    senaryolar = [("(yok: ortak X)", "—", ortak)] + [
        (f"+ {sutun}", grup, ortak + [sutun])
        for grup, sutunlar in gruplar
        for sutun in sutunlar if sutun in df.columns
    ]
    n_agac = 10 if hizli else 100
    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, grup, sutunlar in senaryolar:
            sayisal, kategorik = veri.tur_ayir(egitim, sutunlar)
            X_train, X_test = egitim.loc[:, sutunlar], test.loc[:, sutunlar]
            sinif_modeli = _sinif_modeli(sayisal, kategorik, n_agac).set_params(model__n_jobs=2)
            sinif_modeli.fit(X_train, y_sinif_train)
            reg_modeli = _reg_modeli(sayisal, kategorik, n_agac).set_params(model__n_jobs=2)
            reg_modeli.fit(X_train.loc[egitim_maskesi], y_reg_train)
            sinif_skorlari = _sinif_test_skorlari(sinif_modeli, X_test, y_sinif_test)
            satirlar.append({
                "Eklenen": ad,
                "Grup": grup,
                "Test ROC AUC": sinif_skorlari["Test ROC AUC"],
                "Test F1": sinif_skorlari["Test F1"],
                "Test R²": r2_score(y_reg_test, reg_modeli.predict(X_test.loc[test_maskesi])),
            })
    return pd.DataFrame(satirlar)


def dnrday_slos_kaniti(df):
    """Eksik DNR grubu dahil, tüm grup satırları içinde eşleşme oranını verir."""
    esit = df["dnrday"].eq(df["slos"]).fillna(False)
    return esit.groupby(df["dnr"], dropna=False).agg(
        n="size", **{"dnrday = slos oranı": "mean"},
    )


def _olcekleyici_istatistikleri(on_isleme):
    donusturucu = on_isleme.named_steps["sutun_donusturucu"]
    sayisal_dilim = donusturucu.output_indices_["sayisal"]
    if sayisal_dilim.start == sayisal_dilim.stop:
        return pd.DataFrame(columns=["ortalama", "std"], dtype=float)
    scaler = donusturucu.named_transformers_["sayisal"].named_steps["scaler"]
    sutunlar = donusturucu.get_feature_names_out()[sayisal_dilim]
    return pd.DataFrame({"ortalama": scaler.mean_, "std": np.sqrt(scaler.var_)}, index=sutunlar)


def _on_islemeleri_fit_et(df, X_train, X_test):
    sayisal, kategorik = veri.tur_ayir(X_train, X_train.columns)
    toplam_idx = X_train.index.union(X_test.index, sort=False)
    X_toplam = df.loc[toplam_idx, X_train.columns]
    return (
        on_isleyici(sayisal, kategorik, olcekle=True).fit(X_train),
        on_isleyici(sayisal, kategorik, olcekle=True).fit(X_toplam),
    )


def olcekleyici_farki(df, train_idx, test_idx):
    """Ortak sayısal sütunlarda en büyük ham ve z-ölçeğindeki ortalama farkını bulur."""
    X_train, X_test, _, _ = siniflandirma.X_y_hazirla(df, train_idx, test_idx)
    with threadpool_limits(limits=1):
        dogru, yanlis = _on_islemeleri_fit_et(df, X_train, X_test)
    egitim = _olcekleyici_istatistikleri(dogru)
    toplam = _olcekleyici_istatistikleri(yanlis)
    # Eksik sütun eleme iki fit'te farklı sütunlar bırakabilir.
    egitim, toplam = egitim.align(toplam, join="inner", axis=0)
    ham_fark = (egitim["ortalama"] - toplam["ortalama"]).abs()
    z_fark = ham_fark / egitim["std"].replace(0, np.nan)
    satirlar = []
    for ad, fark in (("En büyük ham fark", ham_fark), ("En büyük z farkı", z_fark)):
        fark = fark.dropna()
        sutun = fark.idxmax().removeprefix("sayisal__") if not fark.empty else None
        satirlar.append({"Ölçüm": ad, "Değer": fark.max(), "Sütun": sutun})
    return pd.DataFrame(satirlar).set_index("Ölçüm")


def on_isleme_sizintisi(df, train_idx, test_idx, tohumlar=(0, 1, 2, 3, 4), hizli=False):
    """Ön işleme kapsamını eşlenik MLP tohumlarıyla karşılaştırır ve test skorlarını özetler."""
    X_train, X_test, y_train, y_test = siniflandirma.X_y_hazirla(df, train_idx, test_idx)
    satirlar = []
    with threadpool_limits(limits=2):
        on_isleyiciler = _on_islemeleri_fit_et(df, X_train, X_test)
        donusumler = [
            (on_isleme.transform(X_train), on_isleme.transform(X_test))
            for on_isleme in on_isleyiciler
        ]
        for tohum in tohumlar:
            skorlar = []
            for Xtr, Xte in donusumler:
                model = MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    alpha=1e-4,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    max_iter=5 if hizli else 300,
                    random_state=tohum,
                )
                model.fit(Xtr, y_train)
                skorlar.append(_sinif_test_skorlari(model, Xte, y_test))
            dogru, yanlis = skorlar
            satirlar.append({
                "Tohum": tohum,
                "Doğru F1": dogru["Test F1"],
                "Yanlış F1": yanlis["Test F1"],
                "Fark F1": yanlis["Test F1"] - dogru["Test F1"],
                "Doğru AUC": dogru["Test ROC AUC"],
                "Yanlış AUC": yanlis["Test ROC AUC"],
                "Fark AUC": yanlis["Test ROC AUC"] - dogru["Test ROC AUC"],
            })
    ayrinti = pd.DataFrame(satirlar)
    ozet = pd.DataFrame({
        metrik: {
            "Doğru (ort ± std)": _skor_ozeti(ayrinti[f"Doğru {metrik}"], ddof=1),
            "Yanlış (ort ± std)": _skor_ozeti(ayrinti[f"Yanlış {metrik}"], ddof=1),
            "Fark Y−D (ort ± std)": _skor_ozeti(ayrinti[f"Fark {metrik}"], ddof=1),
        }
        for metrik in ("F1", "AUC")
    }).T
    return ayrinti, ozet


def secim_sizintisi(y, n_gurultu=1000, k=20):
    """Gürültüde tüm veriyle ve kat içinde seçimi aynı CV ayarlarıyla karşılaştırır.

    Küçük deney için n_gurultu ve k ayarlanır.
    """
    X = np.random.default_rng(SEED).standard_normal((len(y), n_gurultu))
    cv = siniflandirma.cv_duzeni()
    dogru_model = Pipeline([
        ("secim", SelectKBest(f_classif, k=k)),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        X_secilen = SelectKBest(f_classif, k=k).fit_transform(X, y)
        for ad, model, X_cv in (
            ("Yanlış: özellik seçimi CV'den önce", LogisticRegression(max_iter=1000), X_secilen),
            ("Doğru: seçim Pipeline içinde (her katta)", dogru_model, X),
        ):
            skorlar = cross_val_score(
                model, X_cv, y, cv=cv, scoring="roc_auc", n_jobs=2, error_score="raise",
            )
            satirlar.append({
                "Senaryo": ad,
                "CV ROC AUC (ort ± std)": _skor_ozeti(skorlar),
                "CV ROC AUC ort": skorlar.mean(),
            })
    return pd.DataFrame(satirlar)
