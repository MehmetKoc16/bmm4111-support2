"""SUPPORT2 hastane mortalitesi için model seçimi ve son değerlendirme."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, validation_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .on_isleme import on_isleyici
from .veri import SEED, SINIF_HEDEF, ozellik_sutunlari


def X_y_hazirla(df, train_idx, test_idx):
    """Ortak özellikleri ve ikili hedefi bölmenin satır etiketlerine göre ayırır."""
    ozellikler = ozellik_sutunlari(df)
    return (
        df.loc[train_idx, ozellikler],
        df.loc[test_idx, ozellikler],
        df.loc[train_idx, SINIF_HEDEF],
        df.loc[test_idx, SINIF_HEDEF],
    )


def cv_duzeni():
    """Model araması ve doğrulama eğrisi için aynı tabakalı bölmeleri kurar."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def model_tanimlari(sayisal, kategorik, hizli=False):
    """Modelleri ve arama ızgaralarını kurar. Hızlı mod sentetik testler içindir."""
    baseline = Pipeline([
        ("model", DummyClassifier(strategy="most_frequent", random_state=SEED)),
    ])
    ann = Pipeline([
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=True)),
        # Erken durdurma, her eğitim parçasının %10'unu iç doğrulamaya ayırır.
        # Tabakalı CV performansı, bu parçanın dışındaki CV doğrulama katında ölçülür.
        ("model", MLPClassifier(
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            max_iter=5 if hizli else 300,
            random_state=SEED,
        )),
    ])
    rf = Pipeline([
        # Ağaç bölmeleri değerlerin sırasına dayanır, bu yüzden ölçekleme gerekmez.
        ("on_isleme", on_isleyici(sayisal, kategorik, olcekle=False)),
        ("model", RandomForestClassifier(
            n_estimators=5 if hizli else 200,
            n_jobs=1,
            random_state=SEED,
        )),
    ])
    ann_izgara = {
        "model__hidden_layer_sizes": [(16,), (64,), (64, 32)],
        "model__alpha": [1e-4, 1e-2, 1.0],
    }
    rf_izgara = {
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 5],
        "model__class_weight": [None, "balanced"],
    }
    if hizli:
        ann_izgara = {parametre: degerler[:1] for parametre, degerler in ann_izgara.items()}
        rf_izgara = {parametre: degerler[:1] for parametre, degerler in rf_izgara.items()}
    return {
        "Baseline": (baseline, {}),
        "ANN": (ann, ann_izgara),
        "Random Forest": (rf, rf_izgara),
    }


def modelleri_sec(X_train, y_train, tanimlar, cv):
    """Yalnız eğitim verisiyle arama ve refit yapar. Test verisi almaz."""
    sonuclar = {}
    # En fazla iki CV işi çalışır. Her işin BLAS/OpenMP paralelliği bir iş parçacığıdır.
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for ad, (model, izgara) in tanimlar.items():
            arama = GridSearchCV(
                model,
                izgara,
                cv=cv,
                scoring="f1",
                return_train_score=True,
                n_jobs=2,
                refit=True,
                error_score="raise",
            )
            sonuclar[ad] = arama.fit(X_train, y_train)
    return sonuclar


def _metrikler(y, tahmin):
    return {
        "Accuracy": accuracy_score(y, tahmin),
        "Precision": precision_score(y, tahmin, pos_label=1, zero_division=0),
        "Recall": recall_score(y, tahmin, pos_label=1, zero_division=0),
        "F1": f1_score(y, tahmin, pos_label=1, zero_division=0),
        "macro F1": f1_score(y, tahmin, average="macro", zero_division=0),
    }


def degerlendir(arama_sonuclari, X_train, y_train, X_test, y_test, *, egitim_ayrintisi=False):
    """Refit modellerini ölçer. İstenirse özetle birlikte eğitim metriklerini döndürür."""
    satirlar, egitim_satirlari = [], []
    with threadpool_limits(limits=1):
        for ad, arama in arama_sonuclari.items():
            model = arama.best_estimator_
            egitim = _metrikler(y_train, model.predict(X_train))
            test = _metrikler(y_test, model.predict(X_test))
            cv_std = arama.cv_results_["std_test_score"][arama.best_index_]
            parametreler = {
                ad.removeprefix("model__"): deger for ad, deger in arama.best_params_.items()
            }
            satirlar.append({
                "Model": ad,
                "En iyi parametreler": parametreler,
                "CV F1 (ort ± std)": f"{arama.best_score_:.4f} ± {cv_std:.4f}",
                "Eğitim F1": egitim["F1"],
                "Test F1": test["F1"],
                "Test Accuracy": test["Accuracy"],
                "Test Precision": test["Precision"],
                "Test Recall": test["Recall"],
                "Test macro F1": test["macro F1"],
                "Yorum": "",
            })
            egitim_satirlari.append({"Model": ad, **egitim})
    tablo = pd.DataFrame(satirlar)
    if egitim_ayrintisi:
        return tablo, pd.DataFrame(egitim_satirlari)
    return tablo


def mimari_tablosu(mlp_arama):
    """Her mimariyi CV F1'i en yüksek alpha değeriyle gösterir."""
    sonuclar = pd.DataFrame(mlp_arama.cv_results_).rename(columns={
        "param_model__hidden_layer_sizes": "Mimari",
        "param_model__alpha": "Alpha",
        "mean_train_score": "Eğitim F1 (ort)",
        "std_train_score": "Eğitim F1 (std)",
        "mean_test_score": "CV F1 (ort)",
        "std_test_score": "CV F1 (std)",
    })
    en_iyiler = sonuclar.groupby("Mimari", sort=False)["CV F1 (ort)"].idxmax()
    return sonuclar.loc[en_iyiler, [
        "Mimari", "Alpha", "Eğitim F1 (ort)", "Eğitim F1 (std)", "CV F1 (ort)", "CV F1 (std)",
    ]].reset_index(drop=True)


def ann_validation_egrisi(mlp_arama, X_train, y_train, cv):
    """Seçilen ANN mimarisinde alpha için eğitim ve CV F1 tablosu ile figürü döndürür."""
    alphalari = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        egitim, dogrulama = validation_curve(
            mlp_arama.best_estimator_, X_train, y_train,
            param_name="model__alpha", param_range=alphalari, cv=cv, scoring="f1",
            n_jobs=2, error_score="raise",
        )
    tablo = pd.DataFrame({"Alpha": alphalari})
    fig, eksen = plt.subplots(layout="constrained")
    for ad, skorlar in [("Eğitim", egitim), ("CV", dogrulama)]:
        ortalama = skorlar.mean(axis=1)
        std = skorlar.std(axis=1)
        tablo[f"{ad} F1 (ort)"] = ortalama
        tablo[f"{ad} F1 (std)"] = std
        cizgi, = eksen.plot(alphalari, ortalama, marker="o", label=ad)
        eksen.fill_between(alphalari, ortalama - std, ortalama + std,
                           color=cizgi.get_color(), alpha=0.2)
    mimari = mlp_arama.best_params_["model__hidden_layer_sizes"]
    eksen.set(xscale="log", xlabel="Alpha", ylabel="Pozitif sınıf F1",
              title=f"ANN doğrulama eğrisi · {mimari}")
    eksen.legend()
    return tablo, fig


def karmasiklik_matrisleri(arama_sonuclari, X_test, y_test):
    """ANN ve Random Forest test karmaşıklık matrislerini tek figürde döndürür."""
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    with threadpool_limits(limits=1):
        for ad, eksen in zip(("ANN", "Random Forest"), eksenler):
            tahmin = arama_sonuclari[ad].best_estimator_.predict(X_test)
            ConfusionMatrixDisplay.from_predictions(
                y_test, tahmin, labels=[0, 1], display_labels=["Yaşadı (0)", "Öldü (1)"],
                ax=eksen, colorbar=False, cmap="Blues",
            )
            eksen.set(title=ad, xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf")
    return fig
