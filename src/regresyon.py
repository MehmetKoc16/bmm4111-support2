"""SUPPORT2 yatış maliyeti için model seçimi ve son değerlendirme."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .on_isleme import on_isleyici
from .veri import SEED, ozellik_sutunlari, regresyon_hedefi


def X_y_hazirla(df, train_idx, test_idx):
    """Ortak bölmeyi koruyarak pozitif maliyetli satırları ve log1p hedefini seçer."""
    ozellikler = ozellik_sutunlari(df)
    egitim, test = df.loc[train_idx], df.loc[test_idx]
    # Bölmeden sonra her parçada geçerli maliyetler seçilir. Log, yüksek maliyetlerin
    # karesel hataya etkisini azaltır.
    egitim_maskesi, y_train = regresyon_hedefi(egitim)
    test_maskesi, y_test = regresyon_hedefi(test)
    return (
        egitim.loc[egitim_maskesi, ozellikler],
        test.loc[test_maskesi, ozellikler],
        y_train,
        y_test,
    )


def cv_duzeni():
    """Eğitim kümesinde karıştırılmış, tekrarlanabilir beş kat kurar."""
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def model_tanimlari(sayisal, kategorik, hizli=False):
    """Modelleri ve arama ızgaralarını kurar. Hızlı mod sentetik testler içindir."""
    # Ortalama tahmini özellikleri kullanmaz. Log ölçekte test R²'si sıfıra yakındır.
    baseline = Pipeline([
        ("on_isleme", "passthrough"),
        ("model", DummyRegressor(strategy="mean")),
    ])
    ridge = Pipeline([
        # Ölçekleme, L2 cezasını özelliklerin ölçü birimlerinden bağımsız kılar.
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=True)),
        ("model", Ridge(random_state=SEED)),
    ])
    rf = Pipeline([
        # Ağaç bölmeleri özelliklerin sırasına dayanır.
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
        ("model", RandomForestRegressor(
            n_estimators=10 if hizli else 200,
            n_jobs=1,
            random_state=SEED,
        )),
    ])
    ridge_izgara = {"model__alpha": [0.1, 1, 10, 100]}
    rf_izgara = {
        "model__min_samples_leaf": [1, 5],
        "model__max_features": [0.33, 1.0],
    }
    if hizli:
        ridge_izgara = {parametre: degerler[:1] for parametre, degerler in ridge_izgara.items()}
        rf_izgara = {parametre: degerler[:1] for parametre, degerler in rf_izgara.items()}
    return {
        "Baseline": (baseline, {}),
        "Ridge": (ridge, ridge_izgara),
        "Random Forest": (rf, rf_izgara),
    }


def modelleri_sec(X_train, y_train, tanimlar, cv):
    """Yalnız eğitimde CV ve refit yapar. Test verisi almaz."""
    sonuclar = {}
    # İki CV işi çalışabilir, her işin BLAS/OpenMP paralelliği bir iş parçacığıdır.
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, (model, izgara) in tanimlar.items():
            arama = GridSearchCV(
                model,
                izgara,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                return_train_score=True,
                n_jobs=2,
                refit=True,
                error_score="raise",
            )
            sonuclar[ad] = arama.fit(X_train, y_train)
    return sonuclar


def _metrikler(y, tahmin):
    # Log hedefteki oran maliyetin yüzde hatasını vermez. Gerçek maliyetler pozitiftir.
    gercek_dolar, tahmin_dolar = np.expm1(y), np.expm1(tahmin)
    return {
        "MAE": mean_absolute_error(y, tahmin),
        "MSE": mean_squared_error(y, tahmin),
        "RMSE": root_mean_squared_error(y, tahmin),
        "R²": r2_score(y, tahmin),
        "MAPE ($, %)": 100 * np.mean(np.abs(gercek_dolar - tahmin_dolar) / gercek_dolar),
        "MAE ($)": mean_absolute_error(gercek_dolar, tahmin_dolar),
        "R² ($)": r2_score(gercek_dolar, tahmin_dolar),
    }


def degerlendir(aramalar, X_train, y_train, X_test, y_test):
    """Refit modellerinin eğitim ve test ölçütlerini ayrı satırlarda döndürür."""
    satirlar = []
    with threadpool_limits(limits=1):
        for ad, arama in aramalar.items():
            cv_std = arama.cv_results_["std_test_score"][arama.best_index_]
            parametreler = {
                parametre.removeprefix("model__"): deger
                for parametre, deger in arama.best_params_.items()
            }
            for kume, X, y in [("Eğitim", X_train, y_train), ("Test", X_test, y_test)]:
                satirlar.append({
                    "Model": ad,
                    "Küme": kume,
                    "En iyi parametreler": parametreler,
                    "CV RMSE (ort ± std)": f"{-arama.best_score_:.4f} ± {cv_std:.4f}",
                    **_metrikler(y, arama.best_estimator_.predict(X)),
                    "Yorum": "",
                })
    return pd.DataFrame(satirlar).round(4)


def smearing_tablosu(aramalar, X_train, y_train, X_test, y_test, cv):
    """Kat dışı eğitim artıklarından bulunan model bazlı S ile dolar tahminlerini karşılaştırır."""
    gercek_dolar = np.expm1(np.asarray(y_test, dtype=np.float64))
    gercek_ortalama = gercek_dolar.mean()
    egitim_log = np.asarray(y_train, dtype=np.float64)
    satirlar = []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad in ("Ridge", "Random Forest"):
            model = aramalar[ad].best_estimator_
            oof = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=2)
            s = np.exp(egitim_log - oof).mean()
            tahmin_log = np.asarray(model.predict(X_test), dtype=np.float64)
            for donusum, tahmin_dolar in (
                ("Naif (expm1)", np.expm1(tahmin_log)),
                ("Smearing", np.exp(tahmin_log) * s - 1),
            ):
                satirlar.append({
                    "Model": ad,
                    "Dönüşüm": donusum,
                    "S": s,
                    "Test MAE ($)": mean_absolute_error(gercek_dolar, tahmin_dolar),
                    "Test R² ($)": r2_score(gercek_dolar, tahmin_dolar),
                    "Test MAPE ($, %)": 100 * np.mean(np.abs(gercek_dolar - tahmin_dolar) / gercek_dolar),
                    "Ortalama tahmin ($)": tahmin_dolar.mean(),
                    "Gerçek ortalama ($)": gercek_ortalama,
                })
    return pd.DataFrame(satirlar)


def arama_tablosu(arama):
    """Her aday ayar için kat eğitim ve doğrulama RMSE değerlerini özetler."""
    sonuclar = arama.cv_results_
    parametreler = pd.DataFrame([
        {ad.removeprefix("model__"): deger for ad, deger in ayarlar.items()}
        for ayarlar in sonuclar["params"]
    ])
    return parametreler.assign(**{
        "Eğitim RMSE (ort)": -sonuclar["mean_train_score"],
        "Eğitim RMSE (std)": sonuclar["std_train_score"],
        "CV RMSE (ort)": -sonuclar["mean_test_score"],
        "CV RMSE (std)": sonuclar["std_test_score"],
    }).round(4)


def _test_tahminleri(aramalar, X_test):
    with threadpool_limits(limits=1):
        return {
            ad: aramalar[ad].best_estimator_.predict(X_test)
            for ad in ("Ridge", "Random Forest")
        }


def gercek_tahmin_grafigi(aramalar, X_test, y_test):
    """Ridge ve Random Forest'ın gerçek ve tahmin edilen log maliyetlerini çizer."""
    tahminler = _test_tahminleri(aramalar, X_test)
    degerler = np.concatenate([y_test, *tahminler.values()])
    sinirlar = (degerler.min(), degerler.max())
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for (ad, tahmin), eksen in zip(tahminler.items(), eksenler):
        test_r2 = r2_score(y_test, tahmin)
        eksen.scatter(y_test, tahmin, s=8, alpha=0.3)
        eksen.plot(sinirlar, sinirlar, "--", color="gray")
        eksen.set(
            xlim=sinirlar, ylim=sinirlar, xlabel="Gerçek log1p(totcst)",
            ylabel="Tahmin edilen log1p(totcst)", title=f"{ad} · Test R² = {test_r2:.3f}",
        )
        eksen.set_aspect("equal")
    return fig


def artik_grafigi(aramalar, X_test, y_test):
    """Test tahminlerine karşı log ölçekteki artıkları çizer."""
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained")
    for (ad, tahmin), eksen in zip(_test_tahminleri(aramalar, X_test).items(), eksenler):
        eksen.scatter(tahmin, y_test - tahmin, s=8, alpha=0.3)
        eksen.axhline(0, linestyle="--", color="gray")
        eksen.set(title=ad, xlabel="Tahmin edilen log1p(totcst)", ylabel="Artık (gerçek − tahmin)")
    return fig


def rf_onem_grafigi(rf_arama):
    """En yüksek safsızlık tabanlı öneme sahip 15 dönüştürülmüş özelliği çizer."""
    adimlar = rf_arama.best_estimator_.named_steps
    adlar = adimlar["on_isleme"].get_feature_names_out()
    onemler = adimlar["model"].feature_importances_
    # Safsızlık tabanlı önem, daha çok bölünme seçeneği sunan özelliklere yanlı olabilir.
    ilk_15 = np.argsort(onemler)[-15:]
    fig, eksen = plt.subplots(figsize=(8, 5), layout="constrained")
    eksen.barh(adlar[ilk_15], onemler[ilk_15])
    eksen.set(title="Random Forest özellik önemi", xlabel="Safsızlık tabanlı önem")
    return fig
