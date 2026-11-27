"""Görevlerin paylaştığı tabakalı eğitim ve test bölmesi."""

from sklearn.model_selection import train_test_split

from .veri import SEED, SINIF_HEDEF


def bol(df):
    """Eğitim ve test için df.loc ile kullanılabilen satır etiketlerini döndürür."""
    return train_test_split(
        df.index.to_numpy(),
        test_size=0.2,
        stratify=df[SINIF_HEDEF],
        random_state=SEED,
    )
