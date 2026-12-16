"""Ana modellerden bağımsız eğitim deneyleri."""

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .on_isleme import on_isleyici
from .veri import SEED, SINIF_HEDEF, ozellik_sutunlari, regresyon_hedefi, tur_ayir


SOSYAL_SENARYOLAR = (
    ("Tüm sütunlar", ()),
    ("edu, income yok", ("edu", "income")),
    ("edu, income, race yok", ("edu", "income", "race")),
)


def _cv_ozeti(skorlar):
    return f"{skorlar.mean():.4f} ± {skorlar.std():.4f}"


def _rf_cv_satiri(X_train, y_train, Xr_train, yr_train, cv_sinif, cv_reg, agac_sayisi,
                  eksik_gostergesi=False):
    """Sabit Random Forest ayarlarıyla iki görevin CV özetlerini üretir."""
    sayisal, kategorik = tur_ayir(X_train, X_train.columns)
    isleyici = on_isleyici(sayisal, kategorik, olcekle=False, eksik_gostergesi=eksik_gostergesi)
    sinif_modeli = Pipeline([
        ("on_isleme", isleyici),
        ("model", RandomForestClassifier(
            n_estimators=agac_sayisi, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=1,
        )),
    ])
    reg_modeli = Pipeline([
        ("on_isleme", isleyici),
        ("model", RandomForestRegressor(
            n_estimators=agac_sayisi, max_features=0.33, min_samples_leaf=5,
            random_state=SEED, n_jobs=1,
        )),
    ])
    sinif_skorlari = cross_validate(
        sinif_modeli, X_train, y_train, cv=cv_sinif,
        scoring=["f1", "roc_auc"], n_jobs=2, error_score="raise",
    )
    reg_skorlari = cross_validate(
        reg_modeli, Xr_train, yr_train, cv=cv_reg,
        scoring="neg_root_mean_squared_error", n_jobs=2, error_score="raise",
    )
    return {
        "Sınıflandırma CV F1 (ort ± std)": _cv_ozeti(sinif_skorlari["test_f1"]),
        "Sınıflandırma CV ROC AUC (ort ± std)": _cv_ozeti(sinif_skorlari["test_roc_auc"]),
        "Regresyon CV RMSE (ort ± std)": _cv_ozeti(-reg_skorlari["test_score"]),
    }


def eksiklik_gostergesi_deneyi(df, train_idx, cv_sinif, cv_reg, hizli=False):
    """Sayısal eksiklik göstergelerini sabit Random Forest ayarlarıyla eğitimde karşılaştırır."""
    egitim = df.loc[train_idx]
    X_train = egitim[ozellik_sutunlari(egitim)]
    y_train = egitim[SINIF_HEDEF]
    gecerli, yr_train = regresyon_hedefi(egitim)
    Xr_train = X_train.loc[gecerli]
    agac_sayisi = 10 if hizli else 200

    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, gosterge in (("Gösterge yok", False), ("Eksiklik göstergesi", True)):
            sonuc = _rf_cv_satiri(
                X_train, y_train, Xr_train, yr_train, cv_sinif, cv_reg, agac_sayisi,
                eksik_gostergesi=gosterge,
            )
            # CV her katta pipeline'ı klonlar. Sayı tam eğitim kümesinde ölçülür.
            sayisal, kategorik = tur_ayir(X_train, X_train.columns)
            isleyici = on_isleyici(sayisal, kategorik, olcekle=False, eksik_gostergesi=gosterge)
            sutun_adlari = isleyici.fit(X_train).get_feature_names_out()
            sonuc.update({
                "Ön işleme": ad,
                "Gösterge sütunu sayısı": sum("missingindicator" in sutun for sutun in sutun_adlari),
            })
            satirlar.append(sonuc)
    return pd.DataFrame(satirlar)[[
        "Ön işleme", "Sınıflandırma CV F1 (ort ± std)",
        "Sınıflandırma CV ROC AUC (ort ± std)", "Regresyon CV RMSE (ort ± std)",
        "Gösterge sütunu sayısı",
    ]]


def sosyal_sutun_deneyi(df, train_idx, cv_sinif, cv_reg, hizli=False):
    """Eğitim CV'sinde edu, income ve race sütunlarının katkısını karşılaştırır."""
    egitim = df.loc[train_idx]
    X_tam = egitim[ozellik_sutunlari(egitim)]
    y_train = egitim[SINIF_HEDEF]
    gecerli, yr_train = regresyon_hedefi(egitim)
    agac_sayisi = 10 if hizli else 200

    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, cikarilacak in SOSYAL_SENARYOLAR:
            X_train = X_tam.drop(columns=list(cikarilacak))
            Xr_train = X_train.loc[gecerli]
            sonuc = _rf_cv_satiri(
                X_train, y_train, Xr_train, yr_train, cv_sinif, cv_reg, agac_sayisi,
            )
            satirlar.append({
                "Sütunlar": ad,
                "Özellik sayısı": X_train.shape[1],
                **sonuc,
            })
    return pd.DataFrame(satirlar)[[
        "Sütunlar", "Özellik sayısı", "Sınıflandırma CV F1 (ort ± std)",
        "Sınıflandırma CV ROC AUC (ort ± std)", "Regresyon CV RMSE (ort ± std)",
    ]]


def bolme_duyarliligi_deneyi(df, tohumlar=tuple(range(12)), hizli=False):
    """Seçilmiş ANN ve Random Forest'ı farklı eğitim/test bölmelerinde yeniden sınar.

    Ayarlar ana bölmenin (SEED) eğitiminde seçildiği için tablo model seçimi değil,
    tek bölmeye dayanan test sonucunun ne kadar oynayabileceğinin betimlemesidir.
    Özetler ana bölmeyi içermez.
    """
    if SEED in tohumlar:
        raise ValueError("Ana bölmenin tohumu karşılaştırma tohumları arasında olamaz.")
    X, y = df[ozellik_sutunlari(df)], df[SINIF_HEDEF]
    sayisal, kategorik = tur_ayir(X, X.columns)
    modeller = {
        "ANN": Pipeline([
            ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=True)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-4, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=10,
                max_iter=5 if hizli else 300, random_state=SEED,
            )),
        ]),
        "Random Forest": Pipeline([
            ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
            ("model", RandomForestClassifier(
                n_estimators=10 if hizli else 200, max_depth=10, min_samples_leaf=5,
                class_weight="balanced", random_state=SEED, n_jobs=2,
            )),
        ]),
    }

    skorlar = {ad: [] for ad in modeller}
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for tohum in (SEED, *tohumlar):
            egitim, test = train_test_split(
                df.index.to_numpy(), test_size=0.2, stratify=y, random_state=tohum,
            )
            for ad, model in modeller.items():
                # Ön işleme de her bölmenin yalnız kendi eğitiminden öğrenilir.
                egitilmis = clone(model).fit(X.loc[egitim], y.loc[egitim])
                olasilik = egitilmis.predict_proba(X.loc[test])[:, 1]
                skorlar[ad].append((
                    f1_score(y.loc[test], egitilmis.predict(X.loc[test])),
                    roc_auc_score(y.loc[test], olasilik),
                ))

    satirlar = []
    for ad, ciftler in skorlar.items():
        ana_f1 = ciftler[0][0]
        f1, auc = np.array(ciftler[1:]).T
        satirlar.append({
            "Model": ad,
            "Ana bölme test F1": round(ana_f1, 4),
            "Bölme sayısı": len(f1),
            "Test F1 (ort ± std)": _cv_ozeti(f1),
            "Test F1 (en az)": round(f1.min(), 4),
            "Test F1 (en çok)": round(f1.max(), 4),
            "Test ROC AUC (ort ± std)": _cv_ozeti(auc),
        })
    return pd.DataFrame(satirlar)
