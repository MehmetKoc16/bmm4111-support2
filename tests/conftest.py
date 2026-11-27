"""Ağsız testlerin ortak sentetik hasta kayıtları."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DEPO_KOKU = Path(__file__).resolve().parents[1]
if str(DEPO_KOKU) not in sys.path:
    sys.path.insert(0, str(DEPO_KOKU))


@pytest.fixture
def hasta_verisi():
    satir = np.arange(100)
    df = pd.DataFrame({
        "id": satir + 1000,
        "age": 40 + satir % 30,
        "death": satir % 3 == 0,
        "sex": np.where(satir % 2 == 0, "female", "male"),
        "hospdead": (satir % 4 == 0).astype(int),
        "slos": satir % 10 + 1,
        "d.time": satir % 25 + 1,
        "sfdm2": "no(M2 and SIP pres)",
        "avtisst": 15.0,
        "dnr": "no dnr",
        "dnrday": 1,
        "totcst": 1000.0 + satir * 10,
        "totmcst": 900.0 + satir * 10,
        "charges": 1100.0 + satir * 10,
        "temp": 37.0,
        "meanbp": 80.0,
        "glucose": np.where(satir < 50, np.nan, 100.0 + satir),
    }, index=satir + 200)
    df.loc[200, "age"] = 120
    df.loc[200, "temp"] = np.nan
    return df
