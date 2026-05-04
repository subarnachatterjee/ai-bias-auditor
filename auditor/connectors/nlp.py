# auditor/connectors/nlp.py
"""
Connector for HuggingFace text classification models.
Accepts model_name or a local path. Returns binary predictions.
"""
from __future__ import annotations
import numpy as np
from typing import List, Optional
from transformers import pipeline


class NLPConnector:
    """
    Wraps a HuggingFace text-classification pipeline.

    Usage
    -----
    connector = NLPConnector("distilbert-base-uncased-finetuned-sst-2-english")
    predictions = connector.predict(["I love this!", "This is terrible."])
    # → np.array([1, 0])
    """

    def __init__(
        self,
        model_name: str,
        positive_label: str = "LABEL_1",
        batch_size: int = 32,
        device: int = -1,  # -1 = CPU
    ):
        self.model_name = model_name
        self.positive_label = positive_label
        self.batch_size = batch_size
        self._pipe = pipeline(
            "text-classification",
            model=model_name,
            device=device,
            truncation=True,
            max_length=512,
        )

    def predict(self, texts: List[str]) -> np.ndarray:
        """
        Run inference in batches, return binary predictions.
        The positive class label must match `self.positive_label`.
        """
        results = self._pipe(texts, batch_size=self.batch_size)
        return np.array([
            1 if r["label"] == self.positive_label else 0
            for r in results
        ])

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return raw confidence scores for the positive class."""
        results = self._pipe(texts, batch_size=self.batch_size)
        return np.array([
            r["score"] if r["label"] == self.positive_label else 1 - r["score"]
            for r in results
        ])
