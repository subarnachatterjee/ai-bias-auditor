# auditor/router.py
"""
Auto-detects the input modality and dispatches to the correct connector.
"""
from __future__ import annotations
from enum import Enum
from pathlib import Path
from typing import List, Union
import pandas as pd
import numpy as np


class Modality(str, Enum):
    NLP = "nlp"
    TABULAR = "tabular"
    VISION = "vision"


def detect_modality(
    data: Union[pd.DataFrame, List[str], List[Path]],
    model_path: str = None,
) -> Modality:
    """
    Heuristic modality detection.

    Rules (in priority order):
    1. If data is a list of Path objects → Vision
    2. If data is a list of strings → NLP
    3. If data is a DataFrame → Tabular
    4. Model path suffix can override: '.pt' / '.pth' → Vision
    """
    if isinstance(data, list):
        if data and isinstance(data[0], Path):
            return Modality.VISION
        if data and isinstance(data[0], str):
            return Modality.NLP
    if isinstance(data, pd.DataFrame):
        return Modality.TABULAR
    if model_path:
        suffix = Path(model_path).suffix.lower()
        if suffix in {".pt", ".pth", ".onnx"}:
            return Modality.VISION
    raise ValueError("Could not auto-detect modality from the provided data.")


def get_connector(modality: Modality, model_name: str, **kwargs):
    """Factory: return the correct connector for a given modality."""
    if modality == Modality.NLP:
        from auditor.connectors.nlp import NLPConnector
        return NLPConnector(model_name, **kwargs)
    elif modality == Modality.TABULAR:
        from auditor.connectors.tabular import TabularConnector
        return TabularConnector(model_name, **kwargs)
    elif modality == Modality.VISION:
        from auditor.connectors.vision import VisionConnector
        return VisionConnector(model_name, **kwargs)
    raise ValueError(f"Unknown modality: {modality}")
