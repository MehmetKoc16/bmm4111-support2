"""SUPPORT2 hasta yatışları için denetimsiz K-Means değerlendirmesi."""

from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .veri import REG_HEDEF, SEED, SINIF_HEDEF

KUMELEME_OZELLIKLERI = [
    "age", "num.co", "scoma", "meanbp", "wblc", "hrt", "resp", "temp",
    "pafi", "alb", "bili", "crea", "sod", "ph", "adlsc",
]
LOG_SUTUNLARI = ["wblc", "bili", "crea"]


def kumeleme_verisi(df, train_idx, test_idx):
    """Ortak bölmedeki ham kümeleme özelliklerini satır sırasıyla seçer."""
    return (
        df.loc[train_idx, KUMELEME_OZELLIKLERI],
        df.loc[test_idx, KUMELEME_OZELLIKLERI],
    )


def on_isleyici_kume():
    """Yalnız eğitimde fit edilecek log, medyan doldurma ve z-skor adımlarını kurar."""
    # Ardışık sütun grupları, adlarla birlikte özgün sütun sırasını da korur.
    donusumler = []
    for no, (log_al, sutunlar) in enumerate(
        groupby(KUMELEME_OZELLIKLERI, key=LOG_SUTUNLARI.__contains__)
    ):
        donusum = (
            FunctionTransformer(np.log1p, feature_names_out="one-to-one") if log_al else "passthrough"
        )
        donusumler.append((f"grup_{no}", donusum, list(sutunlar)))
    return Pipeline([
        ("log", ColumnTransformer(donusumler, remainder="passthrough", verbose_feature_names_out=False)),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])


def kmeans_kur(k):
    """K-Means'i k-means++ ve en düşük SSE'yi seçen on başlatmayla kurar."""
    return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED)


def kmeans_fit(Z_train, k):
    """Modeli yalnız eğitim verisinde fit eder. Test verisi almaz."""
    with threadpool_limits(limits=2):
        return kmeans_kur(k).fit(Z_train)


def k_tarama(Z_train, k_degerleri):
    """Eğitim SSE'sini ve en çok 4.000 satırdan hesaplanan silüeti döndürür."""
    satirlar = []
    with threadpool_limits(limits=2):
        for k in k_degerleri:
            model = kmeans_kur(k).fit(Z_train)
            silhuet = silhouette_score(Z_train, model.labels_, sample_size=4000, random_state=SEED)
            satirlar.append({"k": k, "SSE": model.inertia_, "silüet": silhuet})
    return pd.DataFrame(satirlar, columns=["k", "SSE", "silüet"])


def k_onerisi(tablo):
    """En yüksek silüetli k'yı, eşitlik varsa en küçük k'yı döndürür."""
    return int(tablo.loc[tablo["silüet"].eq(tablo["silüet"].max()), "k"].min())


def dirsek_onerisi(tablo):
    """Ölçeklenmiş SSE eğrisinin uçlarını birleştiren doğrunun en altındaki k'yı bulur."""
    sirali = tablo.sort_values("k")
    k, sse = sirali["k"].to_numpy(), sirali["SSE"].to_numpy()
    if len(k) < 3 or sse[0] <= sse[-1]:
        return None
    x = (k - k[0]) / (k[-1] - k[0])
    y = (sse - sse[-1]) / (sse[0] - sse[-1])
    fark = (1 - x - y)[1:-1]
    return int(k[1 + fark.argmax()]) if fark.max() > 1e-12 else None


def dirsek_silhuet_grafigi(tablo):
    """SSE dirsek eğrisini ve silüet eğrisini yan yana çizer."""
    sirali = tablo.sort_values("k")
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for eksen, sutun, baslik in zip(eksenler, ["SSE", "silüet"], ["Dirsek eğrisi", "Silüet eğrisi"]):
        eksen.plot(sirali["k"], sirali[sutun], "o-")
        eksen.set(title=baslik, xlabel="Küme sayısı (k)", ylabel=sutun, xticks=sirali["k"])
    return fig


def butunluk_ayrilik(Z, etiketler, merkezler):
    """Küme içi SSE, kümeler arası SSB ve toplam TSS değerlerini hesaplar."""
    Z = np.asarray(Z)
    sse = np.square(Z - np.asarray(merkezler)[etiketler]).sum()
    tss = np.square(Z - Z.mean(axis=0)).sum()
    return {"SSE": float(sse), "SSB": float(tss - sse), "TSS": float(tss)}


def kume_silhuet_tablosu(Z, etiketler):
    """Tüm eğitim satırlarından küme boyutlarını ve ortalama silüetleri döndürür."""
    with threadpool_limits(limits=2):
        silhuetler = silhouette_samples(Z, etiketler)
    tablo = pd.DataFrame({"küme": np.asarray(etiketler), "silüet": silhuetler})
    return tablo.groupby("küme")["silüet"].agg(n="size", silüet="mean")


def baslangic_duyarliligi(Z_train, k):
    """On ayrı rastgele başlangıcı k-means++ ile seçilen SSE ile karşılaştırır."""
    sseler = []
    with threadpool_limits(limits=2):
        for tohum in range(SEED, SEED + 10):
            model = kmeans_kur(k).set_params(init="random", n_init=1, random_state=tohum)
            sseler.append(model.fit(Z_train).inertia_)
        secilen_sse = kmeans_kur(k).fit(Z_train).inertia_
    return pd.DataFrame(
        [
            [min(sseler), np.mean(sseler), max(sseler), np.nan],
            [np.nan, np.nan, np.nan, secilen_sse],
        ],
        index=pd.Index(["Rastgele (10 × 1)", "k-means++ (1 × 10)"], name="Başlatma"),
        columns=["SSE min", "SSE ort", "SSE maks", "Seçilen SSE"],
    )


def rastgele_kiyas(Z_train, k, tekrar=20):
    """Gerçek veriyi, sütunları bağımsız permüte edilen eğitim verileriyle karşılaştırır."""
    Z_train = np.asarray(Z_train)
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=2):
        gercek_model = kmeans_kur(k).fit(Z_train)
        # Gerçek ve permüte verilerde aynı örnek boyutu ve aynı satır konumları kullanılır.
        gercek_silhuet = silhouette_score(
            Z_train, gercek_model.labels_, sample_size=3000, random_state=SEED,
        )
        satirlar = []
        for _ in range(tekrar):
            Z_perm = np.column_stack([rng.permutation(sutun) for sutun in Z_train.T])
            tohum = int(rng.integers(0, 2**32))
            model = kmeans_kur(k).set_params(random_state=tohum).fit(Z_perm)
            silhuet = silhouette_score(Z_perm, model.labels_, sample_size=3000, random_state=SEED)
            satirlar.append({"SSE": model.inertia_, "silüet": silhuet})

    gercek = pd.Series({"SSE": gercek_model.inertia_, "silüet": gercek_silhuet}, name="Gerçek")
    perm = pd.DataFrame(satirlar)
    ozet = pd.DataFrame({
        "Gerçek": gercek,
        "Rastgele min": perm.min(),
        "Rastgele ort": perm.mean(),
        "Rastgele maks": perm.max(),
    })
    fig, eksenler = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for eksen, olcut in zip(eksenler, gercek.index):
        eksen.hist(perm[olcut], bins="auto", label="Permütasyonlar")
        eksen.axvline(gercek[olcut], color="tab:red", linestyle="--", label="Gerçek veri")
        eksen.set(xlabel=olcut, ylabel="Tekrar sayısı")
    eksenler[0].legend()
    return ozet, fig


def kume_profili(df_train_ham_tam, etiketler):
    """Ham birimlerde küme medyanlarını ve yorum için ayrılan alanları özetler."""
    gruplar = df_train_ham_tam.groupby(np.asarray(etiketler))
    profil = gruplar[KUMELEME_OZELLIKLERI].median()
    profil.insert(0, "n", gruplar.size())
    profil["hospdead oranı"] = gruplar[SINIF_HEDEF].mean()
    profil["totcst medyanı"] = gruplar[REG_HEDEF].median()

    dzgroup_oranlari = gruplar["dzgroup"].value_counts(normalize=True).rename("dzgroup oranı")
    # Her kümede ilk satır en sık tanı grubudur. Eksik tanılar paydaya girmez.
    en_sik = dzgroup_oranlari.groupby(level=0).head(1).reset_index(level="dzgroup")
    profil["en sık dzgroup"] = en_sik["dzgroup"]
    profil["dzgroup oranı"] = en_sik["dzgroup oranı"]
    kadin = df_train_ham_tam["sex"].map({"female": 1, "male": 0})
    profil["kadın oranı"] = kadin.groupby(np.asarray(etiketler)).mean()
    return profil.rename_axis("küme")


def dis_olcutler(kume_etiketleri, sinif_etiketleri):
    """Sınıfı bilinen satırlarda log2 entropiyi ve saflığı elle hesaplar."""
    sinif = pd.Series(np.asarray(sinif_etiketleri), name="sınıf")
    kume = pd.Series(np.asarray(kume_etiketleri), name="küme")
    sayilar = pd.crosstab(kume, sinif).reindex(sorted(kume.unique()), fill_value=0)
    boyutlar = sayilar.sum(axis=1)
    oranlar = sayilar.div(boyutlar.replace(0, np.nan), axis=0)
    # 0 log2(0) terimi sıfırdır. Etiketi olmayan kümelerin ölçütü NaN kalır.
    pozitif = oranlar.where(oranlar.gt(0))
    entropi = -(pozitif * np.log2(pozitif)).sum(axis=1, min_count=1)
    saflik = oranlar.max(axis=1)
    tablo = pd.DataFrame({"n": boyutlar, "entropi": entropi, "saflık": saflik})
    agirliklar = boyutlar / boyutlar.sum()
    return (
        tablo,
        float((agirliklar * entropi).sum(min_count=1)),
        float((agirliklar * saflik).sum(min_count=1)),
    )


def pca_grafigi(Z_train, etiketler, kmeans):
    """Eğitimde öğrenilen iki PCA bileşenine hastaları ve merkezleri yansıtır."""
    etiketler = np.asarray(etiketler)
    with threadpool_limits(limits=2):
        pca = PCA(n_components=2, svd_solver="full")
        noktalar = pca.fit_transform(Z_train)
        merkezler = pca.transform(kmeans.cluster_centers_)
    fig, eksen = plt.subplots(figsize=(7, 5), layout="constrained")
    for kume in np.unique(etiketler):
        maske = etiketler == kume
        eksen.scatter(noktalar[maske, 0], noktalar[maske, 1], s=8, alpha=0.4, label=f"Küme {kume}")
    eksen.scatter(merkezler[:, 0], merkezler[:, 1], marker="X", c="black", s=85, label="Merkezler")
    oran = pca.explained_variance_ratio_
    eksen.set(xlabel=f"PC1 ({oran[0]:.1%})", ylabel=f"PC2 ({oran[1]:.1%})")
    eksen.legend()
    return fig


def profil_isi_haritasi(Z_train, etiketler, sutun_adlari):
    """Eğitim kümesi başına ortalama z-skorlarını sıfır merkezli renkle gösterir."""
    ortalamalar = pd.DataFrame(Z_train, columns=sutun_adlari).groupby(np.asarray(etiketler)).mean()
    degerler = ortalamalar.to_numpy()
    sinir = max(np.abs(degerler).max(), 1.0)
    fig, eksen = plt.subplots(
        figsize=(max(6, 0.7 * ortalamalar.shape[1]), max(3, 1.7 + 0.4 * len(ortalamalar))),
        layout="constrained",
    )
    harita = eksen.imshow(degerler, cmap="RdBu_r", vmin=-sinir, vmax=sinir, aspect="auto")
    eksen.set_xticks(range(ortalamalar.shape[1]), ortalamalar.columns, rotation=45, ha="right")
    eksen.set_yticks(range(len(ortalamalar)), ortalamalar.index)
    eksen.set_ylabel("Küme")
    for (satir, sutun), deger in np.ndenumerate(degerler):
        renk = "white" if abs(deger) > 0.6 * sinir else "black"
        eksen.text(sutun, satir, f"{deger:.2f}", ha="center", va="center", color=renk, fontsize=8)
    fig.colorbar(harita, ax=eksen, label="Ortalama z-skoru")
    return fig
