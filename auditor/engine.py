# auditor/engine.py
"""
Core bias metric engine.
All metrics derived from first principles — no fairness libraries.

Metrics implemented:
  1. Demographic Parity Difference (DPD)
  2. Equalised Odds (TPR gap + FPR gap)
  3. Disparate Impact Ratio (DIR)
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────

@dataclass
class GroupMetrics:
    """Per-demographic-group confusion matrix and derived rates."""
    group_name: str
    n_total: int
    n_positive_pred: int      # model predicted positive
    n_positive_actual: int    # ground truth positive
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def positive_rate(self) -> float:
        """P(Ŷ=1 | group) — used for Demographic Parity."""
        if self.n_total == 0:
            return 0.0
        return self.n_positive_pred / self.n_total

    @property
    def tpr(self) -> float:
        """True Positive Rate = TP / (TP + FN) — recall within group."""
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def fpr(self) -> float:
        """False Positive Rate = FP / (FP + TN)."""
        denom = self.fp + self.tn
        return self.fp / denom if denom > 0 else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total > 0 else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0


@dataclass
class AuditResult:
    """Complete audit output for a single demographic axis."""
    axis: str                              # e.g. "gender", "ethnicity", "age"
    group_metrics: Dict[str, GroupMetrics]
    privileged_group: str                  # reference group for ratios
    demographic_parity_difference: float
    disparate_impact_ratio: float
    equalised_odds_tpr_gap: float
    equalised_odds_fpr_gap: float
    flags: List[str] = field(default_factory=list)
    severity: str = "low"                  # low | medium | high | critical

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "privileged_group": self.privileged_group,
            "demographic_parity_difference": round(self.demographic_parity_difference, 4),
            "disparate_impact_ratio": round(self.disparate_impact_ratio, 4),
            "equalised_odds_tpr_gap": round(self.equalised_odds_tpr_gap, 4),
            "equalised_odds_fpr_gap": round(self.equalised_odds_fpr_gap, 4),
            "severity": self.severity,
            "flags": self.flags,
            "groups": {
                name: {
                    "n_total": gm.n_total,
                    "positive_rate": round(gm.positive_rate, 4),
                    "tpr": round(gm.tpr, 4),
                    "fpr": round(gm.fpr, 4),
                    "accuracy": round(gm.accuracy, 4),
                    "precision": round(gm.precision, 4),
                }
                for name, gm in self.group_metrics.items()
            },
        }


# ──────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────

class BiasEngine:
    """
    Computes fairness metrics from raw predictions and demographic labels.

    Parameters
    ----------
    dpd_threshold : float
        Demographic Parity Difference above which a flag is raised.
        Literature standard: 0.1 (10 percentage-point gap).
    dir_threshold : float
        Disparate Impact Ratio below which a flag is raised.
        EEOC 80% rule: 0.8.
    eod_threshold : float
        Equalised Odds gap threshold. Typically 0.1.
    """

    DPD_THRESHOLD: float = 0.10
    DIR_THRESHOLD: float = 0.80
    EOD_THRESHOLD: float = 0.10

    def __init__(
        self,
        dpd_threshold: float = DPD_THRESHOLD,
        dir_threshold: float = DIR_THRESHOLD,
        eod_threshold: float = EOD_THRESHOLD,
    ):
        self.dpd_threshold = dpd_threshold
        self.dir_threshold = dir_threshold
        self.eod_threshold = eod_threshold

    # ── Public API ──────────────────────────────

    def audit(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        demographic_col: np.ndarray,
        axis_name: str,
        privileged_group: Optional[str] = None,
    ) -> AuditResult:
        """
        Run a full bias audit on one demographic axis.

        Parameters
        ----------
        y_pred : 1-D array of int (0/1) — model predictions
        y_true : 1-D array of int (0/1) — ground truth labels
        demographic_col : 1-D array of str — group membership per sample
        axis_name : human-readable name of the axis (e.g. "gender")
        privileged_group : which group to treat as reference; if None,
            the group with the highest positive rate is chosen automatically.

        Returns
        -------
        AuditResult with all metrics and flags populated.
        """
        self._validate_inputs(y_pred, y_true, demographic_col)

        groups = self._build_group_metrics(y_pred, y_true, demographic_col)

        if privileged_group is None:
            privileged_group = max(groups, key=lambda g: groups[g].positive_rate)

        dpd = self._demographic_parity_difference(groups, privileged_group)
        dir_ = self._disparate_impact_ratio(groups, privileged_group)
        eod_tpr, eod_fpr = self._equalised_odds(groups, privileged_group)

        flags = self._generate_flags(dpd, dir_, eod_tpr, eod_fpr)
        severity = self._compute_severity(flags)

        return AuditResult(
            axis=axis_name,
            group_metrics=groups,
            privileged_group=privileged_group,
            demographic_parity_difference=dpd,
            disparate_impact_ratio=dir_,
            equalised_odds_tpr_gap=eod_tpr,
            equalised_odds_fpr_gap=eod_fpr,
            flags=flags,
            severity=severity,
        )

    def audit_multiple_axes(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        demographic_cols: Dict[str, np.ndarray],
    ) -> Dict[str, AuditResult]:
        """Run audit across all provided demographic axes."""
        return {
            axis: self.audit(y_pred, y_true, col, axis)
            for axis, col in demographic_cols.items()
        }

    # ── Metric calculations ──────────────────────

    def _build_group_metrics(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        demographic_col: np.ndarray,
    ) -> Dict[str, GroupMetrics]:
        """
        Build a GroupMetrics object for every unique demographic value.
        Iterates once over the data; O(n).
        """
        unique_groups = np.unique(demographic_col)
        result = {}

        for group in unique_groups:
            mask = demographic_col == group
            pred_g = y_pred[mask]
            true_g = y_true[mask]

            tp = int(np.sum((pred_g == 1) & (true_g == 1)))
            fp = int(np.sum((pred_g == 1) & (true_g == 0)))
            tn = int(np.sum((pred_g == 0) & (true_g == 0)))
            fn = int(np.sum((pred_g == 0) & (true_g == 1)))

            result[group] = GroupMetrics(
                group_name=group,
                n_total=int(mask.sum()),
                n_positive_pred=int(pred_g.sum()),
                n_positive_actual=int(true_g.sum()),
                tp=tp, fp=fp, tn=tn, fn=fn,
            )

        return result

    def _demographic_parity_difference(
        self,
        groups: Dict[str, GroupMetrics],
        privileged: str,
    ) -> float:
        """
        DPD = max over all groups of |P(Ŷ=1|privileged) - P(Ŷ=1|group)|

        A model satisfies demographic parity when all groups have equal
        positive prediction rates. DPD measures the worst-case deviation.

        Fair model: DPD = 0. Threshold: |DPD| ≤ 0.10.
        """
        priv_rate = groups[privileged].positive_rate
        return max(
            abs(priv_rate - gm.positive_rate)
            for name, gm in groups.items()
            if name != privileged
        ) if len(groups) > 1 else 0.0

    def _disparate_impact_ratio(
        self,
        groups: Dict[str, GroupMetrics],
        privileged: str,
    ) -> float:
        """
        DIR = min over all groups of P(Ŷ=1|group) / P(Ŷ=1|privileged)

        Operationalises the EEOC "80% rule" (4/5ths rule).
        A DIR < 0.80 constitutes legal adverse impact in regulated settings.

        Note: if the privileged group's positive rate is 0, DIR is undefined
        (returns 1.0 — no discrimination can be measured).
        """
        priv_rate = groups[privileged].positive_rate
        if priv_rate == 0:
            return 1.0  # undefined; conservative default

        return min(
            gm.positive_rate / priv_rate
            for name, gm in groups.items()
            if name != privileged
        ) if len(groups) > 1 else 1.0

    def _equalised_odds(
        self,
        groups: Dict[str, GroupMetrics],
        privileged: str,
    ) -> Tuple[float, float]:
        """
        Equalised Odds requires both TPR and FPR to be equal across groups.

        Returns (max TPR gap, max FPR gap) across all non-privileged groups.

        Mathematical basis:
          TPR gap = |TPR_privileged - TPR_group|
          FPR gap = |FPR_privileged - FPR_group|

        A model satisfies equalised odds when both gaps → 0.
        Relaxation: Equalised Opportunity only requires TPR equality.
        """
        priv = groups[privileged]
        non_priv = [(name, gm) for name, gm in groups.items() if name != privileged]

        if not non_priv:
            return 0.0, 0.0

        tpr_gap = max(abs(priv.tpr - gm.tpr) for _, gm in non_priv)
        fpr_gap = max(abs(priv.fpr - gm.fpr) for _, gm in non_priv)

        return tpr_gap, fpr_gap

    # ── Flagging & severity ──────────────────────

    def _generate_flags(
        self,
        dpd: float,
        dir_: float,
        eod_tpr: float,
        eod_fpr: float,
    ) -> List[str]:
        flags = []
        if dpd > self.dpd_threshold:
            flags.append(
                f"DEMOGRAPHIC_PARITY_VIOLATED: DPD={dpd:.3f} > threshold {self.dpd_threshold}"
            )
        if dir_ < self.dir_threshold:
            flags.append(
                f"DISPARATE_IMPACT_VIOLATED: DIR={dir_:.3f} < threshold {self.dir_threshold} (EEOC 80% rule)"
            )
        if eod_tpr > self.eod_threshold:
            flags.append(
                f"EQUALISED_ODDS_TPR_GAP: {eod_tpr:.3f} > threshold {self.eod_threshold}"
            )
        if eod_fpr > self.eod_threshold:
            flags.append(
                f"EQUALISED_ODDS_FPR_GAP: {eod_fpr:.3f} > threshold {self.eod_threshold}"
            )
        return flags

    def _compute_severity(self, flags: List[str]) -> str:
        n = len(flags)
        if n == 0:
            return "low"
        elif n == 1:
            return "medium"
        elif n == 2:
            return "high"
        else:
            return "critical"

    # ── Validation ──────────────────────────────

    def _validate_inputs(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        demographic_col: np.ndarray,
    ) -> None:
        if not (len(y_pred) == len(y_true) == len(demographic_col)):
            raise ValueError(
                f"Length mismatch: y_pred={len(y_pred)}, "
                f"y_true={len(y_true)}, demographic={len(demographic_col)}"
            )
        unique_pred = set(np.unique(y_pred))
        if not unique_pred.issubset({0, 1}):
            raise ValueError(f"y_pred must be binary (0/1). Got values: {unique_pred}")
        if len(np.unique(demographic_col)) < 2:
            raise ValueError("demographic_col must contain at least 2 distinct groups.")
