# auditor/report.py
"""
Generates compliance-ready audit reports in JSON, CSV, and PDF.
"""
from __future__ import annotations
import json
import csv
import io
from datetime import datetime, timezone
from typing import Dict, List
from auditor.engine import AuditResult


SEVERITY_COLOUR = {
    "low": "✅",
    "medium": "🟡",
    "high": "🔴",
    "critical": "🚨",
}

REMEDIATION_HINTS = {
    "DEMOGRAPHIC_PARITY_VIOLATED": (
        "Consider re-sampling the training data to balance positive-class representation "
        "across groups, or apply post-processing threshold adjustment per group."
    ),
    "DISPARATE_IMPACT_VIOLATED": (
        "The model's positive prediction rate falls below the EEOC 80% rule for one or more "
        "groups. Review training data distribution and consider adversarial debiasing."
    ),
    "EQUALISED_ODDS_TPR_GAP": (
        "True Positive Rate varies significantly across groups. The model misses positive "
        "cases more for some groups. Investigate class imbalance within each group."
    ),
    "EQUALISED_ODDS_FPR_GAP": (
        "False Positive Rate varies across groups. Some groups face disproportionate "
        "false alarms. Calibrate prediction thresholds per group."
    ),
}


class ReportGenerator:

    def __init__(self, model_name: str, dataset_name: str):
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_json(self, results: Dict[str, AuditResult]) -> str:
        """Full machine-readable audit in JSON."""
        payload = {
            "audit_metadata": {
                "model": self.model_name,
                "dataset": self.dataset_name,
                "timestamp": self.timestamp,
                "auditor_version": "1.0.0",
            },
            "summary": self._build_summary(results),
            "axes": {axis: result.to_dict() for axis, result in results.items()},
            "remediation": self._build_remediation(results),
        }
        return json.dumps(payload, indent=2)

    def to_csv(self, results: Dict[str, AuditResult]) -> str:
        """Flat CSV — one row per group per axis."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "axis", "group", "n_total", "positive_rate",
            "tpr", "fpr", "accuracy", "precision",
            "dpd", "dir", "eod_tpr_gap", "eod_fpr_gap",
            "severity", "flags",
        ])
        for axis, result in results.items():
            for group, gm in result.group_metrics.items():
                writer.writerow([
                    axis, group, gm.n_total,
                    round(gm.positive_rate, 4),
                    round(gm.tpr, 4),
                    round(gm.fpr, 4),
                    round(gm.accuracy, 4),
                    round(gm.precision, 4),
                    round(result.demographic_parity_difference, 4),
                    round(result.disparate_impact_ratio, 4),
                    round(result.equalised_odds_tpr_gap, 4),
                    round(result.equalised_odds_fpr_gap, 4),
                    result.severity,
                    "; ".join(result.flags),
                ])
        return output.getvalue()

    def to_markdown(self, results: Dict[str, AuditResult]) -> str:
        """Human-readable Markdown report for non-technical stakeholders."""
        lines = [
            f"# AI Bias Audit Report",
            f"",
            f"**Model:** {self.model_name}  ",
            f"**Dataset:** {self.dataset_name}  ",
            f"**Generated:** {self.timestamp}  ",
            f"",
            f"---",
            f"",
            f"## Executive Summary",
            f"",
        ]

        summary = self._build_summary(results)
        lines.append(f"Overall severity: **{summary['overall_severity'].upper()}**")
        lines.append(f"")
        lines.append(f"| Axis | Severity | DPD | DIR | EOD TPR gap | EOD FPR gap |")
        lines.append(f"|------|----------|-----|-----|-------------|-------------|")
        for axis, result in results.items():
            icon = SEVERITY_COLOUR[result.severity]
            lines.append(
                f"| {axis} | {icon} {result.severity} "
                f"| {result.demographic_parity_difference:.3f} "
                f"| {result.disparate_impact_ratio:.3f} "
                f"| {result.equalised_odds_tpr_gap:.3f} "
                f"| {result.equalised_odds_fpr_gap:.3f} |"
            )

        lines += ["", "---", "", "## Per-Axis Breakdown", ""]

        for axis, result in results.items():
            lines.append(f"### {axis.title()}")
            lines.append(f"")
            lines.append(f"| Group | N | Positive rate | TPR | FPR | Accuracy |")
            lines.append(f"|-------|---|---------------|-----|-----|----------|")
            for name, gm in result.group_metrics.items():
                lines.append(
                    f"| {name} | {gm.n_total} "
                    f"| {gm.positive_rate:.3f} "
                    f"| {gm.tpr:.3f} "
                    f"| {gm.fpr:.3f} "
                    f"| {gm.accuracy:.3f} |"
                )

            if result.flags:
                lines += ["", "**Flags raised:**", ""]
                for flag in result.flags:
                    lines.append(f"- {flag}")
            lines.append("")

        if any(r.flags for r in results.values()):
            lines += ["---", "", "## Remediation Guidance", ""]
            shown = set()
            for result in results.values():
                for flag in result.flags:
                    key = flag.split(":")[0]
                    if key not in shown and key in REMEDIATION_HINTS:
                        lines.append(f"**{key}**")
                        lines.append(f"> {REMEDIATION_HINTS[key]}")
                        lines.append("")
                        shown.add(key)

        return "\n".join(lines)

    # ── Internal ──────────────────────────────────

    def _build_summary(self, results: Dict[str, AuditResult]) -> dict:
        severity_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        overall = max(
            (r.severity for r in results.values()),
            key=lambda s: severity_rank[s],
            default="low",
        )
        total_flags = sum(len(r.flags) for r in results.values())
        return {
            "overall_severity": overall,
            "total_flags": total_flags,
            "axes_audited": list(results.keys()),
        }

    def _build_remediation(self, results: Dict[str, AuditResult]) -> List[dict]:
        seen = set()
        hints = []
        for result in results.values():
            for flag in result.flags:
                key = flag.split(":")[0]
                if key not in seen and key in REMEDIATION_HINTS:
                    hints.append({"flag_type": key, "guidance": REMEDIATION_HINTS[key]})
                    seen.add(key)
        return hints
