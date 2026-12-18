"""Feature engineering as scikit-learn Pipelines (CRISP-DM: Data Preparation).

Everything is fitted on the training folds only, so cross-validation and the test score are leak-free.
Two variants let us measure what feature engineering is worth:
  * "basic":      minimum needed to run a model (impute + one-hot everything, scale numerics).
  * "engineered": the documented pipeline in the Feature Documentation Table (FDT) of the report.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC


class AdultCleaner(BaseEstimator, TransformerMixin):
    """Row-wise, stateless fixes and derived features. Stateless means nothing is learned from data,
    so applying it before the split cannot leak information."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # FDT: workclass / occupation / native-country -- "?" is informative (missing rows earn >50K
        # at 10% vs 25%), so keep it as its own category instead of imputing the mode.
        for c in ["workclass", "occupation", "native-country"]:
            X[c] = X[c].fillna("Unknown")
        # FDT: capital-gain -- 99999 is a top-code (census cap), not a real amount. Flag it.
        X["capital_gain_capped"] = (X["capital-gain"] >= 99999).astype(int)
        # FDT: capital-gain / capital-loss -- ~92% / ~95% zeros. "Has any" flags carry most of the signal;
        # log1p tames the long tail of the non-zero part.
        X["has_capital_gain"] = (X["capital-gain"] > 0).astype(int)
        X["has_capital_loss"] = (X["capital-loss"] > 0).astype(int)
        X["log_capital_gain"] = np.log1p(X["capital-gain"])
        X["log_capital_loss"] = np.log1p(X["capital-loss"])
        # FDT: marital-status -- 7 levels collapse to the economically meaningful one: a married-with-spouse household.
        X["married"] = X["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"]).astype(int)
        # FDT: hours-per-week -- clip implausible extremes (99 h/week is a top-code).
        X["hours-per-week"] = X["hours-per-week"].clip(upper=80)
        # FDT: drop fnlwgt (census sampling weight, not a property of the person; r = -0.009 with income),
        # education (1-to-1 duplicate of education-num), and the raw capital columns (replaced above).
        return X.drop(columns=["fnlwgt", "education", "capital-gain", "capital-loss", "marital-status"])


ENG_NUMERIC = ["age", "education-num", "hours-per-week", "log_capital_gain", "log_capital_loss"]
ENG_BINARY = ["has_capital_gain", "has_capital_loss", "capital_gain_capped", "married"]
ENG_CATEGORICAL = ["workclass", "occupation", "relationship", "race", "sex", "native-country"]


def _onehot(min_frequency=None):
    return OneHotEncoder(handle_unknown="infrequent_if_exist" if min_frequency else "ignore",
                         min_frequency=min_frequency, sparse_output=False)


def build_preprocessor(variant="engineered", drop=None):
    """drop: input columns removed before modelling (used by the fairness ablation)."""
    drop = set(drop or [])
    if variant == "basic":
        ct = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _onehot())]),
             CATEGORICAL),
        ])
        return Pipeline([("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")), ("ct", ct)])

    if variant == "engineered":
        ct = ColumnTransformer([
            ("num", StandardScaler(), ENG_NUMERIC),
            ("bin", "passthrough", ENG_BINARY),
            # FDT: native-country has 41 levels, 91% "United-States". Levels under 1% of training rows are
            # merged into "infrequent", which also absorbs countries that only appear in the test set.
            ("cat", _onehot(min_frequency=0.01), [c for c in ENG_CATEGORICAL if c not in drop]),
        ])
        return Pipeline([("clean", AdultCleaner()),
                         ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
                         ("ct", ct)])
    raise ValueError(variant)


def _to_object(X):
    """pandas 'string' dtype -> object, so scikit-learn encoders see plain str/NaN."""
    X = X.copy()
    for c in X.columns:
        if pd.api.types.is_string_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X
