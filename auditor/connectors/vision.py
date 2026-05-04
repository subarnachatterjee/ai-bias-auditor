# auditor/connectors/vision.py
"""
Connector for image classification models (torchvision / HuggingFace ViT).
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import List, Union
from PIL import Image


class VisionConnector:
    """
    Wraps a HuggingFace image-classification pipeline for vision models.

    Parameters
    ----------
    model_name : HuggingFace model ID or local path.
    positive_label : the class label to treat as the positive class.
    """

    def __init__(self, model_name: str, positive_label: str = "LABEL_1"):
        from transformers import pipeline
        self.positive_label = positive_label
        self._pipe = pipeline("image-classification", model=model_name)

    def predict(self, image_paths: List[Union[str, Path]]) -> np.ndarray:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        results = self._pipe(images)
        predictions = []
        for result in results:
            top = max(result, key=lambda r: r["score"])
            predictions.append(1 if top["label"] == self.positive_label else 0)
        return np.array(predictions)
