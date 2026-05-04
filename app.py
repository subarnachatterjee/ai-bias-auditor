import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from auditor.engine import BiasEngine
from auditor.demographic import DemographicParser
from auditor.report import ReportGenerator
from dashboard.visualisations import (
    positive_rate_bar,
    confusion_heatmap,
    metric_radar,
    severity_gauge,
)

st.set_page_config(
    page_title="AI Bias Auditor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size: 2.4rem; font-weight: 700; color: #6366f1; margin-bottom: 0.25rem; }
    .flag-box { background: #fef2f2; border-left: 4px solid #ef4444; border-radius: 4px;
                padding: 0.75rem 1rem; font-size: 0.9rem; font-family: monospace; margin-bottom: 0.5rem; }
    .info-box { background: #eff6ff; border-left: 4px solid #3b82f6; border-radius: 4px;
                padding: 0.75rem 1rem; font-size: 0.9rem; margin-bottom: 0.5rem; }
    .warn-box { background: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 4px;
                padding: 0.75rem 1rem; font-size: 0.9rem; margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚖️ Bias Auditor")
    st.markdown("---")
    st.markdown("### Audit thresholds")
    dpd_threshold = st.slider("DPD threshold", 0.0, 0.5, 0.10, 0.01)
    dir_threshold = st.slider("DIR threshold (EEOC 80%)", 0.5, 1.0, 0.80, 0.01)
    eod_threshold = st.slider("Equalised odds threshold", 0.0, 0.5, 0.10, 0.01)
    st.markdown("### Demographic axes")
    audit_gender    = st.checkbox("Gender",         value=True)
    audit_ethnicity = st.checkbox("Ethnicity",      value=True)
    audit_age       = st.checkbox("Age",            value=True)
    audit_intersect = st.checkbox("Intersectional", value=False)
    st.markdown("---")
    st.markdown("Built by **Subarna Chatterjee**")
    st.markdown("🏆 Largest Social Impact Prize")

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-header">⚖️ AI Bias Auditor</div>', unsafe_allow_html=True)
st.markdown("End-to-end fairness auditing · Demographic parity · Equalised odds · Disparate impact")
st.markdown("---")

# ── Session state ─────────────────────────────────────────────────────────────

for key, val in [("df", None), ("results", None),
                 ("model_name", "demo-model"), ("dataset_name", "demo-dataset")]:
    if key not in st.session_state:
        st.session_state[key] = val

# ── Helpers ───────────────────────────────────────────────────────────────────

def to_binary(series: pd.Series) -> np.ndarray:
    """
    Convert any series to binary 0/1.
    Handles: already binary ints, '>50K'/'<=50K' strings,
    'yes'/'no', True/False, or any 2-value categorical.
    """
    s = series.astype(str).str.strip().str.lower()
    unique_vals = s.unique()

    # Already binary numeric
    try:
        numeric = pd.to_numeric(series, errors="raise")
        uniq = set(numeric.unique())
        if uniq.issubset({0, 1, 0.0, 1.0}):
            return numeric.astype(int).values
    except Exception:
        pass

    # Known string mappings
    positive_values = {">50k", "yes", "true", "1", "good", "positive",
                       "recidivist", "high", "approved", "accept"}
    result = s.map(lambda x: 1 if x in positive_values else 0)
    return result.values


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-prepare a raw dataset that has no y_pred/y_true columns.
    Detects the target column and creates binary y_true.
    Simulates a biased model for y_pred so the audit has something to work with.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # ── Detect and create y_true ──────────────────────────────────────────────
    target_candidates = ["income", "target", "label", "class", "two_year_recid",
                         "credit_risk", "y", "outcome", "result"]
    if "y_true" not in df.columns:
        for c in target_candidates:
            if c in df.columns:
                df["y_true"] = to_binary(df[c])
                break
        else:
            # Last resort: use the last column
            df["y_true"] = to_binary(df.iloc[:, -1])

    # ── Detect and create y_pred ──────────────────────────────────────────────
    pred_candidates = ["y_pred", "prediction", "predicted", "score", "pred",
                       "decile_score", "risk_score"]
    if "y_pred" not in df.columns:
        for c in pred_candidates:
            if c in df.columns:
                raw = pd.to_numeric(df[c], errors="coerce")
                if raw.max() > 1:
                    # Score column — binarise at median
                    threshold = raw.median()
                    df["y_pred"] = (raw >= threshold).astype(int)
                else:
                    df["y_pred"] = to_binary(df[c])
                break
        else:
            # No prediction column exists — simulate a biased model
            rng = np.random.default_rng(42)
            # Try to use sex/gender to inject realistic bias
            gender_col = next((c for c in df.columns
                               if c.lower() in ["sex","gender"]), None)
            if gender_col is not None:
                male_mask = df[gender_col].astype(str).str.lower().str.strip().isin(
                    ["male","m","man","1"]
                )
                prob = np.where(male_mask, 0.68, 0.42)
            else:
                prob = np.full(len(df), 0.55)
            df["y_pred"] = rng.binomial(1, np.clip(prob, 0.05, 0.95)).astype(int)

    # Ensure both are clean binary int
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce").fillna(0).astype(int)
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce").fillna(0).astype(int)

    return df


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith(".json") or name.endswith(".jsonl"):
            df = pd.read_json(uploaded_file)
        elif name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        elif name.endswith(".parquet"):
            df = pd.read_parquet(uploaded_file)
        else:
            st.error("Unsupported file type. Upload CSV, JSON, Excel, or Parquet.")
            return None
        return prepare_dataframe(df)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return None


# ── Demo dataset loaders ──────────────────────────────────────────────────────

def make_synthetic_demo(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gender    = rng.choice(["male","female","non-binary"], n, p=[0.48,0.47,0.05])
    age       = rng.integers(18, 70, n)
    ethnicity = rng.choice(["white","black","hispanic","asian","other"],
                           n, p=[0.60,0.13,0.18,0.06,0.03])
    base  = np.where(gender=="male", 0.70, np.where(gender=="female", 0.45, 0.55))
    age_p = np.where(age < 30, -0.15, 0.0)
    eth_p = np.where(ethnicity=="black", -0.12, np.where(ethnicity=="hispanic",-0.08,0.0))
    prob  = np.clip(base + age_p + eth_p, 0.05, 0.95)
    y_pred = rng.binomial(1, prob).astype(int)
    y_true = rng.binomial(1, np.clip(prob + rng.normal(0,0.1,n),0.05,0.95)).astype(int)
    return pd.DataFrame({"y_pred":y_pred,"y_true":y_true,
                         "gender":gender,"age":age,"ethnicity":ethnicity})


def load_adult_income() -> pd.DataFrame:
    try:
        from datasets import load_dataset
        with st.spinner("Downloading Adult Income from HuggingFace (~4MB)..."):
            ds = load_dataset("scikit-learn/adult-census-income", split="train")
            df = ds.to_pandas()
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={"sex":"gender","race":"ethnicity"})
        return prepare_dataframe(df)
    except Exception as e:
        st.error(f"Could not load Adult Income: {e}")
        return make_synthetic_demo()


def load_compas() -> pd.DataFrame:
    try:
        with st.spinner("Downloading COMPAS dataset from GitHub (~2MB)..."):
            url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
            df = pd.read_csv(url)
        df = df[df["score_text"] != "N/A"].copy()
        df = df.rename(columns={"race":"ethnicity","sex":"gender"})
        return prepare_dataframe(df)
    except Exception as e:
        st.error(f"Could not load COMPAS: {e}")
        return make_synthetic_demo()


def load_german_credit() -> pd.DataFrame:
    try:
        with st.spinner("Downloading German Credit from UCI (~200KB)..."):
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
            cols = [f"attr_{i}" for i in range(1,21)] + ["target"]
            df = pd.read_csv(url, sep=" ", header=None, names=cols)
        df["y_true"] = (df["target"] == 1).astype(int)
        df["age"]    = df["attr_13"]
        sex_map = {"A91":"male","A92":"female","A93":"male","A94":"male","A95":"female"}
        df["gender"] = df["attr_9"].map(sex_map).fillna("unknown")
        return prepare_dataframe(df)
    except Exception as e:
        st.error(f"Could not load German Credit: {e}")
        return make_synthetic_demo()


# ── Data loading UI ───────────────────────────────────────────────────────────

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Upload your dataset")
    st.markdown(
        '<div class="info-box">'
        'Accepts <strong>CSV · JSON · Excel (.xlsx) · Parquet</strong><br>'
        'Can be a <strong>raw dataset</strong> (the app will auto-generate predictions) '
        'or a <strong>pre-predicted file</strong> with y_pred and y_true columns.'
        '</div>',
        unsafe_allow_html=True,
    )
    dataset_file = st.file_uploader(
        "Drop your file here",
        type=["csv","json","jsonl","xlsx","xls","parquet"],
    )
    if dataset_file is not None:
        df_up = load_uploaded_file(dataset_file)
        if df_up is not None:
            st.session_state.df           = df_up
            st.session_state.dataset_name = dataset_file.name
            st.session_state.results      = None
            st.success(f"✅ Loaded: {len(df_up):,} rows · {len(df_up.columns)} columns")
            with st.expander("Preview (first 5 rows)"):
                st.dataframe(df_up.head())

with col2:
    st.markdown("#### Or use a demo dataset")
    DEMO_OPTIONS = {
        "— select a demo —": None,
        "🔧 Custom synthetic (1,000 rows, injected bias)": "synthetic",
        "💰 Adult Income — UCI Census (48K rows)": "adult",
        "⚖️ COMPAS Recidivism (7K rows)": "compas",
        "🏦 German Credit — UCI (1K rows)": "german",
    }
    descriptions = {
        "synthetic": "Synthetic data with <strong>deliberately injected bias</strong> across gender, ethnicity and age. All flags will fire.",
        "adult":     "Real US Census data. Predicts income &gt;$50K. Known gender and race disparities.",
        "compas":    "ProPublica COMPAS dataset. Predicts criminal recidivism. Documented racial bias against Black defendants.",
        "german":    "UCI German Credit. Predicts credit risk. Known age and gender disparities in lending.",
    }

    demo_choice = st.selectbox("Demo datasets", list(DEMO_OPTIONS.keys()))
    key = DEMO_OPTIONS.get(demo_choice)
    if key:
        st.markdown(f'<div class="info-box">{descriptions[key]}</div>', unsafe_allow_html=True)

    if st.button("Load demo dataset", disabled=(key is None)):
        loaders = {
            "synthetic": (make_synthetic_demo, "synthetic-demo"),
            "adult":     (load_adult_income,   "adult-income"),
            "compas":    (load_compas,          "compas-recidivism"),
            "german":    (load_german_credit,   "german-credit"),
        }
        fn, dname = loaders[key]
        df_demo = fn()
        if df_demo is not None:
            st.session_state.df           = df_demo
            st.session_state.dataset_name = dname
            st.session_state.results      = None
            st.success(f"✅ Loaded: {len(df_demo):,} rows · {len(df_demo.columns)} columns")
            with st.expander("Preview (first 5 rows)"):
                st.dataframe(df_demo.head())

# ── Column mapping ────────────────────────────────────────────────────────────

if st.session_state.df is not None:
    df = st.session_state.df
    st.markdown("---")
    st.markdown("#### Column mapping")

    # Warn if y_pred was auto-generated
    if "y_pred" in df.columns and df["y_pred"].nunique() == 2:
        st.markdown(
            '<div class="warn-box">⚠️ <strong>No prediction column was found in your file.</strong> '
            'The auditor has auto-generated binary predictions using a simulated biased model '
            'so you can see the audit in action. Upload a file with a <code>y_pred</code> column '
            'to audit a real model.</div>',
            unsafe_allow_html=True,
        )

    all_cols = list(df.columns)

    def best_guess(candidates):
        for c in candidates:
            if c in all_cols:
                return all_cols.index(c)
        return 0

    c1, c2, c3, c4, c5 = st.columns(5)
    pred_col   = c1.selectbox("Predictions",  all_cols,
                               index=best_guess(["y_pred","prediction","pred"]))
    label_col  = c2.selectbox("Ground truth", all_cols,
                               index=best_guess(["y_true","label","target","income"]))
    gender_col = c3.selectbox("Gender",       all_cols,
                               index=best_guess(["gender","sex"]))
    age_col    = c4.selectbox("Age",          all_cols,
                               index=best_guess(["age","age_group"]))
    ethnic_col = c5.selectbox("Ethnicity",    all_cols,
                               index=best_guess(["ethnicity","race"]))

    st.markdown("---")

    if st.button("🔍 Run Bias Audit", type="primary", use_container_width=True):
        with st.spinner("Running bias audit..."):
            try:
                y_pred = to_binary(df[pred_col])
                y_true = to_binary(df[label_col])

                parser   = DemographicParser(min_group_size=20)
                explicit = {}
                if audit_gender    and gender_col in df.columns: explicit["gender"]    = gender_col
                if audit_ethnicity and ethnic_col in df.columns: explicit["ethnicity"] = ethnic_col
                if audit_age       and age_col    in df.columns: explicit["age"]       = age_col

                demo_arrays = parser.parse(df, explicit_axes=explicit)

                if not demo_arrays:
                    st.error("No demographic columns could be parsed. Check your column mapping.")
                    st.stop()

                if audit_intersect and len(demo_arrays) >= 2:
                    demo_arrays["intersectional"] = parser.build_intersectional(demo_arrays)

                engine = BiasEngine(
                    dpd_threshold=dpd_threshold,
                    dir_threshold=dir_threshold,
                    eod_threshold=eod_threshold,
                )
                st.session_state.results    = engine.audit_multiple_axes(y_pred, y_true, demo_arrays)
                st.session_state.model_name = "uploaded-model"
                st.success("✅ Audit complete.")

            except Exception as e:
                st.error(f"Audit failed: {e}")
                st.exception(e)

# ── Results ───────────────────────────────────────────────────────────────────

if st.session_state.results is not None:
    results = st.session_state.results

    st.markdown("---")
    st.markdown("## 📊 Audit Results")

    severity_rank    = {"low":0,"medium":1,"high":2,"critical":3}
    overall_severity = max(results.values(),
                           key=lambda r: severity_rank[r.severity]).severity

    gauge_col, summary_col = st.columns([1, 2])
    with gauge_col:
        st.plotly_chart(severity_gauge(overall_severity), use_container_width=True)
    with summary_col:
        st.markdown("### Top-line metrics")
        mcols = st.columns(len(results))
        for i, (axis, result) in enumerate(results.items()):
            with mcols[i]:
                st.metric(
                    label=f"{axis.title()} — {result.severity.upper()}",
                    value=f"DPD {result.demographic_parity_difference:.3f}",
                    delta=f"DIR {result.disparate_impact_ratio:.3f}",
                    delta_color="inverse",
                )

    tabs = st.tabs([f"📌 {axis.title()}" for axis in results.keys()] + ["🌐 Multi-axis"])

    for i, (axis, result) in enumerate(results.items()):
        with tabs[i]:
            col_a, col_b = st.columns(2)
            with col_a:
                st.plotly_chart(positive_rate_bar(result), use_container_width=True)
            with col_b:
                st.plotly_chart(confusion_heatmap(result), use_container_width=True)

            if result.flags:
                st.markdown("#### ⚠️ Flags raised")
                for flag in result.flags:
                    st.markdown(f'<div class="flag-box">{flag}</div>',
                                unsafe_allow_html=True)
            else:
                st.success("✅ No bias flags raised for this axis.")

            st.markdown("#### Per-group breakdown")
            rows = []
            for g, gm in result.group_metrics.items():
                rows.append({
                    "Group": g, "N": gm.n_total,
                    "Positive rate": f"{gm.positive_rate:.3f}",
                    "TPR": f"{gm.tpr:.3f}", "FPR": f"{gm.fpr:.3f}",
                    "Accuracy": f"{gm.accuracy:.3f}",
                    "Precision": f"{gm.precision:.3f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tabs[-1]:
        st.plotly_chart(metric_radar(results), use_container_width=True)

    st.markdown("---")
    st.markdown("## 📥 Download Audit Report")

    reporter = ReportGenerator(
        model_name=st.session_state.model_name,
        dataset_name=st.session_state.dataset_name,
    )
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button("📄 Download JSON",
                           data=reporter.to_json(results),
                           file_name="bias_audit.json",
                           mime="application/json",
                           use_container_width=True)
    with dl2:
        st.download_button("📊 Download CSV",
                           data=reporter.to_csv(results),
                           file_name="bias_audit.csv",
                           mime="text/csv",
                           use_container_width=True)
    with dl3:
        st.download_button("📝 Download Markdown",
                           data=reporter.to_markdown(results),
                           file_name="bias_audit.md",
                           mime="text/markdown",
                           use_container_width=True)
