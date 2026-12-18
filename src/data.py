"""Load the raw UCI Adult files into clean-typed DataFrames (CRISP-DM: Data Understanding / Preparation).

Only *loading* fixes live here (column names, whitespace, the "?" marker, the "." on test labels).
Every modelling decision (dropping, encoding, scaling) lives in features.py so it is documented in one place.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC + ["income"]]
TARGET = "income"


def _read(path, skip_first_line=False):
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True,
                     skiprows=1 if skip_first_line else 0, na_values="?")
    df = df.dropna(how="all")
    # adult.test writes labels as ">50K." / "<=50K." -- normalise to the train spelling
    df[TARGET] = df[TARGET].str.strip().str.rstrip(".")
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").str.strip()
    return df


def load_raw():
    """Return (train, test) exactly as UCI split them (32,561 / 16,281 rows)."""
    train = _read(RAW / "adult.data")
    test = _read(RAW / "adult.test", skip_first_line=True)  # first line is "|1x3 Cross validator"
    return train, test


def split_xy(df):
    y = (df[TARGET] == ">50K").astype(int).to_numpy()
    return df.drop(columns=[TARGET]), y


def data_version():
    """Data version = short SHA-256 of the two raw files. Any change to the data changes this ID."""
    h = hashlib.sha256()
    for name in ("adult.data", "adult.test"):
        h.update((RAW / name).read_bytes())
    return "adult-uci@" + h.hexdigest()[:12]


if __name__ == "__main__":
    tr, te = load_raw()
    print(tr.shape, te.shape, data_version())
    print(tr.isna().sum()[lambda s: s > 0])
    print(np.round(tr[TARGET].value_counts(normalize=True), 4))
