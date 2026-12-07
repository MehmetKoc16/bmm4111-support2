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

MODEL_TAHMINLERI = ["surv2m", "surv6m", "prg2m", "prg6m"]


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


def _cv_ozeti(skorlar):
    return f"{skorlar.mean():.4f} ± {skorlar.std():.4f}"


def _sinif_test_skorlari(model, X_test, y_test):
    return {
        "Test F1": f1_score(y_test, model.predict(X_test), zero_division=0),
        "Test ROC AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }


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
            model = Pipeline([
                ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
                ("model", RandomForestClassifier(
                    n_estimators=10 if hizli else 200,
                    max_depth=10,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=1,
                    random_state=SEED,
                )),
            ])
            cv_skorlari = cross_validate(
                model, X_train, y_train, cv=cv, scoring="f1", n_jobs=2, error_score="raise",
            )["test_score"]
            model.fit(X_train, y_train)
            satirlar.append({
                "Senaryo": ad,
                "Sütun sayısı": len(sutunlar),
                "CV F1 (ort ± std)": _cv_ozeti(cv_skorlari),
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
            model = Pipeline([
                ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
                ("model", RandomForestRegressor(
                    n_estimators=10 if hizli else 200,
                    max_features=0.33,
                    min_samples_leaf=5,
                    n_jobs=1,
                    random_state=SEED,
                )),
            ])
            cv_skorlari = cross_validate(
                model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error",
                n_jobs=2, error_score="raise",
            )["test_score"]
            model.fit(X_train, y_train)
            tahmin = model.predict(X_test)
            satirlar.append({
                "Senaryo": ad,
                "Sütun sayısı": len(sutunlar),
                "CV RMSE (ort ± std)": _cv_ozeti(-cv_skorlari),
                "Test RMSE": root_mean_squared_error(y_test, tahmin),
                "Test R²": r2_score(y_test, tahmin),
            })
    return pd.DataFrame(satirlar)


def dnrday_slos_kaniti(df):
    """Eksik DNR grubu dahil, tüm grup satırları içinde eşleşme oranını verir."""
    esit = df["dnrday"].eq(df["slos"]).fillna(False)
    return esit.groupby(df["dnr"], dropna=False).agg(
        n="size", **{"dnrday = slos oranı": "mean"},
    )


def _olcekleyici_ortalamalari(on_isleme):
    donusturucu = on_isleme.named_steps["sutun_donusturucu"]
    sayisal_dilim = donusturucu.output_indices_["sayisal"]
    if sayisal_dilim.start == sayisal_dilim.stop:
        return pd.Series(dtype=float)
    scaler = donusturucu.named_transformers_["sayisal"].named_steps["scaler"]
    sutunlar = donusturucu.get_feature_names_out()[sayisal_dilim]
    return pd.Series(scaler.mean_, index=sutunlar)


def on_isleme_sizintisi(df, train_idx, test_idx, hizli=False):
    """Ön işleme kapsamının test skorlarına ve ortak ölçekleyici ortalamalarına etkisini ölçer."""
    X_train, X_test, y_train, y_test = siniflandirma.X_y_hazirla(df, train_idx, test_idx)
    sayisal, kategorik = veri.tur_ayir(X_train, X_train.columns)
    toplam_idx = X_train.index.union(X_test.index, sort=False)
    X_toplam = df.loc[toplam_idx, X_train.columns]
    satirlar, ortalamalar = [], []
    with threadpool_limits(limits=2):
        for ad, X_fit in (
            ("Doğru: ön işleme yalnız eğitimde fit", X_train),
            ("Yanlış: ön işleme bölmeden önce tüm veride fit", X_toplam),
        ):
            on_isleme = on_isleyici(sayisal, kategorik, olcekle=True).fit(X_fit)
            model = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-4,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                max_iter=5 if hizli else 300,
                random_state=SEED,
            )
            model.fit(on_isleme.transform(X_train), y_train)
            satirlar.append({
                "Senaryo": ad,
                **_sinif_test_skorlari(model, on_isleme.transform(X_test), y_test),
            })
            ortalamalar.append(_olcekleyici_ortalamalari(on_isleme))

    # Eksik sütun eleme iki fit'te farklı sütunlar bırakabilir.
    egitim_ort, toplam_ort = ortalamalar[0].align(ortalamalar[1], join="inner")
    fark = (egitim_ort - toplam_ort).abs().max()
    tablo = pd.DataFrame(satirlar)
    tablo["Ölçekleyici ortalamasında en büyük fark"] = fark
    return tablo


def secim_sizintisi(y, n_gurultu=1000, k=20, hizli=False):
    """Gürültüde tüm veriyle ve kat içinde seçimi aynı CV ayarlarıyla karşılaştırır.

    Küçük deney için n_gurultu ve k ayarlanır. Hizli, CV ve model ayarlarını değiştirmez.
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
                "CV ROC AUC (ort ± std)": _cv_ozeti(skorlar),
                "CV ROC AUC ort": skorlar.mean(),
            })
    return pd.DataFrame(satirlar)
