"""Ortak, eğitim verisinden öğrenilen ön işleme adımları."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


class EksikSutunAtici(TransformerMixin, BaseEstimator):
    """Eğitimde eksik oranı eşiği aşan DataFrame sütunlarını çıkarır."""

    def __init__(self, esik=0.40):
        self.esik = esik

    def fit(self, X, y=None):
        if not 0 <= self.esik <= 1:
            raise ValueError("Eksik oranı eşiği 0 ile 1 arasında olmalı.")
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        # Tüm veriyle hesaplamak, testteki eksiklikleri sütun seçimine sızdırır.
        self.eksik_oranlari_ = X.isna().mean()
        atilacak = self.eksik_oranlari_.gt(self.esik)
        self.atilan_sutunlar_ = X.columns[atilacak].tolist()
        self.kalan_sutunlar_ = X.columns[~atilacak].tolist()
        return self

    def transform(self, X):
        check_is_fitted(self, "kalan_sutunlar_")
        return X.loc[:, self.kalan_sutunlar_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "kalan_sutunlar_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("Verilen sütun adları fit sırasında görülen adlarla eşleşmeli.")
        return np.asarray(self.kalan_sutunlar_, dtype=object)


def _kalan_sutun_secici(sutunlar):
    sutunlar = tuple(sutunlar)

    def sec(X):
        return [sutun for sutun in sutunlar if sutun in X.columns]

    return sec


def on_isleyici(sayisal, kategorik, olcekle=True, eksik_gostergesi=False):
    """Eksik sütun eleme, değer doldurma, kodlama ve isteğe bağlı ölçekleme kurar."""
    sayisal_adimlar = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=eksik_gostergesi)),
    ]
    if olcekle:
        sayisal_adimlar.append(("scaler", StandardScaler()))
    kategorik_adimlar = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    # Seçiciler fit sırasında, eksik sütunlar atıldıktan sonra çalışır.
    donusturucu = ColumnTransformer([
        ("sayisal", Pipeline(sayisal_adimlar), _kalan_sutun_secici(sayisal)),
        ("kategorik", Pipeline(kategorik_adimlar), _kalan_sutun_secici(kategorik)),
    ])
    return Pipeline([
        ("eksik_sutun_atici", EksikSutunAtici()),
        ("sutun_donusturucu", donusturucu),
    ])
