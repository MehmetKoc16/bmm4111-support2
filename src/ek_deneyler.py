"""Ana modellerden bağımsız eğitim deneyleri."""

import pandas as pd
from joblib import parallel_config
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .on_isleme import on_isleyici
from .veri import SEED, SINIF_HEDEF, ozellik_sutunlari, regresyon_hedefi, tur_ayir


def _cv_ozeti(skorlar):
    return f"{skorlar.mean():.4f} ± {skorlar.std():.4f}"


def eksiklik_gostergesi_deneyi(df, train_idx, cv_sinif, cv_reg, hizli=False):
    """Sayısal eksiklik göstergelerini sabit Random Forest ayarlarıyla eğitimde karşılaştırır."""
    egitim = df.loc[train_idx]
    X_train = egitim[ozellik_sutunlari(egitim)]
    y_train = egitim[SINIF_HEDEF]
    gecerli, yr_train = regresyon_hedefi(egitim)
    Xr_train = X_train.loc[gecerli]
    sayisal, kategorik = tur_ayir(X_train, X_train.columns)
    agac_sayisi = 10 if hizli else 200

    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, gosterge in (("Gösterge yok", False), ("Eksiklik göstergesi", True)):
            isleyici = on_isleyici(sayisal, kategorik, olcekle=False, eksik_gostergesi=gosterge)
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
            # CV her katta pipeline'ı klonlar. Sütun sayısı tam eğitim kümesinde ölçülür.
            sutun_adlari = isleyici.fit(X_train).get_feature_names_out()
            satirlar.append({
                "Ön işleme": ad,
                "Sınıflandırma CV F1 (ort ± std)": _cv_ozeti(sinif_skorlari["test_f1"]),
                "Sınıflandırma CV ROC AUC (ort ± std)": _cv_ozeti(sinif_skorlari["test_roc_auc"]),
                "Regresyon CV RMSE (ort ± std)": _cv_ozeti(-reg_skorlari["test_score"]),
                "Gösterge sütunu sayısı": sum("missingindicator" in sutun for sutun in sutun_adlari),
            })
    return pd.DataFrame(satirlar)
