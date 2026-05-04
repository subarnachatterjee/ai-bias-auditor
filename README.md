cat > ~/Desktop/ai-bias-auditor/README.md << 'ENDOFFILE'
---
title: AI Bias Auditor
emoji: ⚖️
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.34.0
app_file: app.py
pinned: true
license: apache-2.0
tags:
  - bias
  - fairness
  - audit
  - ai-safety
  - nlp
  - computer-vision
  - tabular
  - governance
  - compliance
---

# ⚖️ AI Bias Auditor

**🏆 Largest Social Impact Prize Winner**

An end-to-end, production-grade AI bias auditing pipeline built from scratch.
Audits model outputs across gender, ethnicity, and age in real time — surfacing
disparate impact with precision and generating structured audit reports accessible
to non-technical compliance stakeholders.

---

## What it does

Upload any model's predictions alongside a dataset containing demographic columns.
The auditor computes three fairness metrics from first principles — no fairness
libraries — flags violations, and generates compliance-ready reports in JSON, CSV,
and Markdown.

Works with **raw datasets** too. If your file has no prediction column, the auditor
auto-detects the target column and simulates predictions so you can explore the
audit pipeline immediately.

---

## Fairness metrics — implemented from scratch

| Metric | What it measures | Threshold |
|--------|-----------------|-----------|
| **Demographic Parity Difference (DPD)** | Gap in positive prediction rates across groups | ≤ 0.10 |
| **Disparate Impact Ratio (DIR)** | EEOC 80% rule — ratio of positive rates | ≥ 0.80 |
| **Equalised Odds — TPR gap** | True Positive Rate gap across groups | ≤ 0.10 |
| **Equalised Odds — FPR gap** | False Positive Rate gap across groups | ≤ 0.10 |

All metrics derived from mathematical first principles. Zero fairness libraries used.

---

## Supported input formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| JSON / JSON Lines | `.json`, `.jsonl` |
| Excel | `.xlsx`, `.xls` |
| Parquet | `.parquet` |

---

## Demo datasets

| Dataset | Rows | Demographic axes | What it shows |
|---------|------|-----------------|---------------|
| 🔧 Custom synthetic | 1,000 | Gender · Ethnicity · Age | Deliberately injected bias — all flags fire |
| 💰 Adult Income (UCI) | 48,842 | Gender · Race · Age | Real income prediction bias |
| ⚖️ COMPAS Recidivism | 6,172 | Race · Sex · Age | Documented racial bias in criminal justice |
| 🏦 German Credit (UCI) | 1,000 | Gender · Age | Lending decision bias |

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/ai-bias-auditor
cd ai-bias-auditor
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Project structure
ai-bias-auditor/
├── app.py                        ← Streamlit dashboard (HF Spaces entry point)
├── requirements.txt
├── auditor/
│   ├── engine.py                 ← Core metric engine (DPD, DIR, Equalised Odds)
│   ├── demographic.py            ← Demographic parsing & normalisation
│   ├── report.py                 ← JSON / CSV / Markdown report generator
│   ├── router.py                 ← Modality auto-detection
│   └── connectors/
│       ├── nlp.py                ← HuggingFace transformer wrapper
│       ├── tabular.py            ← sklearn model wrapper
│       └── vision.py             ← Torchvision wrapper
├── dashboard/
│   └── visualisations.py         ← Plotly chart builders
└── tests/
└── test_engine.py            ← Unit tests for all metrics

---

## How the metrics work

**Demographic Parity Difference** measures whether the model recommends positive
outcomes at equal rates across all groups regardless of ground truth.
`DPD = |P(Ŷ=1 | privileged) - P(Ŷ=1 | group)|`. Fair model: DPD = 0.

**Disparate Impact Ratio** operationalises the EEOC 4/5ths rule.
`DIR = P(Ŷ=1 | disadvantaged) / P(Ŷ=1 | privileged)`.
DIR < 0.80 constitutes legal adverse impact in employment and lending contexts.

**Equalised Odds** requires both True Positive Rate and False Positive Rate to be
equal across all groups. The TPR gap identifies which groups face disproportionate
missed detections. The FPR gap identifies which groups face disproportionate false
alarms. These correspond to fundamentally different types of harm.

Note: satisfying all three criteria simultaneously is mathematically impossible in
most real datasets — this is the Fairness Impossibility Theorem. The auditor
surfaces all violations so compliance teams can make informed trade-off decisions.

---

## Severity levels

| Level | Flags raised | Meaning |
|-------|-------------|---------|
| ✅ Low | 0 | No violations detected |
| 🟡 Medium | 1 | Minor violation — monitor |
| 🔴 High | 2 | Significant bias — review required |
| 🚨 Critical | 3–4 | Severe bias — immediate action required |

---

## Output formats

- **JSON** — machine-readable, structured for ingestion into governance dashboards
- **CSV** — flat per-group breakdown, ready for spreadsheet analysis
- **Markdown** — human-readable compliance report for non-technical stakeholders

---

## Tech stack

Python · NumPy · Pandas · HuggingFace Transformers · scikit-learn · Streamlit · Plotly · FastAPI

---

## Live demo

[HuggingFace Spaces →](https://huggingface.co/spaces/YOUR_USERNAME/ai-bias-auditor)

---

## Author

**Subarna Chatterjee** — AI Master's student, Queen Mary University of London  
Computer Engineering background · AI governance · Fairness in ML
ENDOFFILE
