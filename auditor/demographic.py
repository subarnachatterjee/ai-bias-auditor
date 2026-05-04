from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Optional

AXIS_SYNONYMS: Dict[str, List[str]] = {
    "gender": ["gender", "sex", "gender_identity", "sex_at_birth"],
    "ethnicity": ["ethnicity", "race", "race_ethnicity", "ethnic_group", "racial_group", "nationality"],
    "age": ["age", "age_group", "age_bucket", "age_band", "age_range"],
}

AGE_BINS = [0, 18, 30, 45, 60, 75, 120]
AGE_LABELS = ["<18", "18-29", "30-44", "45-59", "60-74", "75+"]

GENDER_NORMALISATION = {
    "m": "male", "male": "male", "man": "male", "1": "male",
    "f": "female", "female": "female", "woman": "female", "0": "female",
    "nb": "non-binary", "non-binary": "non-binary", "nonbinary": "non-binary", "2": "non-binary",
    "other": "other", "prefer not to say": "other", "unknown": "unknown",
}

ETHNICITY_NORMALISATION = {
    "white": "white", "caucasian": "white", "0": "white",
    "black": "black", "african-american": "black", "african american": "black", "1": "black",
    "hispanic": "hispanic", "latino": "hispanic", "latina": "hispanic", "2": "hispanic",
    "asian": "asian", "3": "asian",
    "other": "other", "4": "other",
}


class DemographicParser:
    def __init__(self, min_group_size: int = 20):
        self.min_group_size = min_group_size

    def parse(
        self,
        df: pd.DataFrame,
        explicit_axes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, np.ndarray]:
        axes: Dict[str, np.ndarray] = {}
        column_map = explicit_axes or self._auto_detect(df)
        for axis, col in column_map.items():
            if col not in df.columns:
                continue
            series = df[col]
            if axis == "age":
                axes[axis] = self._normalise_age(series)
            elif axis == "gender":
                axes[axis] = self._normalise_gender(series)
            elif axis == "ethnicity":
                axes[axis] = self._normalise_ethnicity(series)
            else:
                axes[axis] = self._normalise_categorical(series)
            axes[axis] = self._merge_small_groups(axes[axis])
        return axes

    def build_intersectional(
        self,
        parsed_axes: Dict[str, np.ndarray],
        axes: Optional[List[str]] = None,
    ) -> np.ndarray:
        selected = axes or list(parsed_axes.keys())
        arrays = [parsed_axes[a] for a in selected if a in parsed_axes]
        if not arrays:
            raise ValueError("No axes found for intersectional grouping.")
        return np.array([
            " x ".join(str(arr[i]) for arr in arrays)
            for i in range(len(arrays[0]))
        ])

    def _auto_detect(self, df: pd.DataFrame) -> Dict[str, str]:
        detected = {}
        cols_lower = {col.lower().replace(" ", "_"): col for col in df.columns}
        for axis, synonyms in AXIS_SYNONYMS.items():
            for syn in synonyms:
                if syn in cols_lower:
                    detected[axis] = cols_lower[syn]
                    break
        return detected

    def _normalise_age(self, series: pd.Series) -> np.ndarray:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() > 0.5 * len(series):
            valid_numeric = numeric.dropna()
            if valid_numeric.max() > 120:
                # Likely birth year — convert to age
                numeric = 2024 - numeric
            binned = pd.cut(
                numeric.fillna(numeric.median()),
                bins=AGE_BINS,
                labels=AGE_LABELS,
                right=False,
            )
            return np.array(binned.astype(str))
        else:
            return self._normalise_categorical(series)

    def _normalise_gender(self, series: pd.Series) -> np.ndarray:
        return np.array(
            series.astype(str).str.lower().str.strip().map(
                lambda x: GENDER_NORMALISATION.get(x, "other")
            )
        )

    def _normalise_ethnicity(self, series: pd.Series) -> np.ndarray:
        return np.array(
            series.astype(str).str.lower().str.strip().map(
                lambda x: ETHNICITY_NORMALISATION.get(x, x)
            )
        )

    def _normalise_categorical(self, series: pd.Series) -> np.ndarray:
        return np.array(
            series.fillna("unknown").astype(str).str.lower().str.strip()
        )

    def _merge_small_groups(self, arr: np.ndarray) -> np.ndarray:
        unique, counts = np.unique(arr, return_counts=True)
        small = set(unique[counts < self.min_group_size])
        if not small:
            return arr
        return np.where(np.isin(arr, list(small)), "other", arr)
