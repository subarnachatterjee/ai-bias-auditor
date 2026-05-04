# dashboard/visualisations.py
"""
All Plotly chart builders for the dashboard.
"""
import plotly.graph_objects as go
import plotly.express as px
from auditor.engine import AuditResult
from typing import Dict

SEVERITY_COLORS = {
    "low": "#22c55e",
    "medium": "#f59e0b",
    "high": "#ef4444",
    "critical": "#7c3aed",
}


def positive_rate_bar(result: AuditResult) -> go.Figure:
    """Grouped bar: positive rate per group."""
    groups = list(result.group_metrics.keys())
    rates = [result.group_metrics[g].positive_rate for g in groups]
    colors = [
        "#6366f1" if g == result.privileged_group else "#94a3b8"
        for g in groups
    ]
    fig = go.Figure(go.Bar(
        x=groups, y=rates,
        marker_color=colors,
        text=[f"{r:.1%}" for r in rates],
        textposition="outside",
    ))
    fig.add_hline(
        y=result.group_metrics[result.privileged_group].positive_rate,
        line_dash="dot",
        annotation_text=f"Privileged group: {result.privileged_group}",
        annotation_position="right",
        line_color="#6366f1",
    )
    fig.update_layout(
        title=f"Positive prediction rate — {result.axis}",
        yaxis_title="P(Ŷ=1 | group)",
        yaxis_tickformat=".0%",
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    return fig


def confusion_heatmap(result: AuditResult) -> go.Figure:
    """Heatmap of TPR and FPR per group."""
    groups = list(result.group_metrics.keys())
    tprs = [result.group_metrics[g].tpr for g in groups]
    fprs = [result.group_metrics[g].fpr for g in groups]

    fig = go.Figure(go.Heatmap(
        z=[tprs, fprs],
        x=groups,
        y=["TPR", "FPR"],
        colorscale="RdYlGn",
        zmin=0, zmax=1,
        text=[[f"{v:.2%}" for v in row] for row in [tprs, fprs]],
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title=f"Equalised odds heatmap — {result.axis}",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=60, b=40, l=60, r=40),
    )
    return fig


def metric_radar(results: Dict[str, AuditResult]) -> go.Figure:
    """Radar chart showing all four metrics per axis."""
    fig = go.Figure()
    categories = ["DPD", "1-DIR", "EOD TPR", "EOD FPR"]

    for axis, result in results.items():
        values = [
            result.demographic_parity_difference,
            1 - result.disparate_impact_ratio,   # invert so higher = worse
            result.equalised_odds_tpr_gap,
            result.equalised_odds_fpr_gap,
        ]
        values_closed = values + [values[0]]
        categories_closed = categories + [categories[0]]

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            name=axis,
            opacity=0.6,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Bias metric radar (higher = more biased)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=80, b=40, l=40, r=40),
    )
    return fig


def severity_gauge(severity: str) -> go.Figure:
    """Gauge chart showing overall audit severity."""
    rank = {"low": 0.15, "medium": 0.45, "high": 0.70, "critical": 0.92}
    val = rank.get(severity, 0)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=val * 100,
        number={"suffix": "%", "valueformat": ".0f"},
        title={"text": f"Overall severity: {severity.upper()}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": SEVERITY_COLORS[severity]},
            "steps": [
                {"range": [0, 30], "color": "#dcfce7"},
                {"range": [30, 55], "color": "#fef9c3"},
                {"range": [55, 80], "color": "#fee2e2"},
                {"range": [80, 100], "color": "#ede9fe"},
            ],
        },
    ))
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(t=60, b=20, l=20, r=20),
    )
    return fig
