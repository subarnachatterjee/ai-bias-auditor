# auditor/connectors/tabular.py
"""
Connector for scikit-learn compatible classifiers.
Any model with a .predict() method works.
"""
from __future__ import annotations
import numpy as np
import joblib
from pathlib import Path
from typing import Union
import pandas as pd


class TabularConnector:
    """
    Wraps a trained sklearn-compatible classifier.

    Parameters
    ----------
    model : a fitted estimator object or a path to a .joblib / .pkl file.
    feature_cols : which DataFrame columns to use as features.
        If None, all non-demographic, non-label columns are used.
    """

    def __init__(
        self,
        model: Union[object, str, Path],
        feature_cols: list = None,
    ):
        if isinstance(model, (str, Path)):
            self.model = joblib.load(model)
        else:
            self.model = model
        self.feature_cols = feature_cols

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols] if self.feature_cols else df
        return self.model.predict(X).astype(int)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols] if self.feature_cols else df
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        raise AttributeError(f"{type(self.model).__name__} has no predict_proba.")
