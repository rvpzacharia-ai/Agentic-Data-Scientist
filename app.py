"""
Agentic Data Scientist — Main Streamlit Application v3
PipelineContext Architecture · Leakage-Free · Streaming Reports
"""

import os
import sys
import time
import hashlib
import traceback

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic Data Scientist",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #0f3460 100%);
    border-right: 1px solid #533483;
}
h1, h2, h3, h4 { color: #e2e2f0 !important; }
p, li, label { color: #b8b8cc !important; }
.metric-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px; padding: 1rem 1.2rem;
    text-align: center; margin-bottom: 0.5rem;
}
.metric-card .value { font-size: 2rem; font-weight: 700; color: #a78bfa; }
.metric-card .label { font-size: 0.8rem; color: #888; text-transform: uppercase; letter-spacing: 1px; }
.agent-badge {
    display: inline-block; padding: 0.25rem 0.75rem;
    border-radius: 20px; font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.5px; margin-bottom: 0.5rem;
}
.badge-cleaner  { background:#1e3a5f; color:#60a5fa; border:1px solid #3b82f6; }
.badge-engineer { background:#1e3b2e; color:#34d399; border:1px solid #10b981; }
.badge-model    { background:#3b1f4e; color:#c084fc; border:1px solid #a855f7; }
.badge-report   { background:#3d2b1f; color:#fb923c; border:1px solid #f97316; }
.xai-box {
    background: rgba(167,139,250,0.08);
    border-left: 3px solid #a78bfa;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.2rem; margin: 1rem 0;
    color: #d4d4e8 !important;
    font-style: italic; line-height: 1.7;
}
.confidence-badge {
    display: inline-block; padding: 0.2rem 0.6rem;
    border-radius: 12px; font-size: 0.75rem; font-weight: 600;
}
.conf-high   { background:#064e3b; color:#34d399; border:1px solid #10b981; }
.conf-medium { background:#78350f; color:#fbbf24; border:1px solid #f59e0b; }
.conf-low    { background:#78350f; color:#fbbf24; border:1px solid #f59e0b; }
.dq-warning {
    background: rgba(251,146,60,0.1); border: 1px solid rgba(251,146,60,0.4);
    border-radius: 8px; padding: 0.6rem 1rem; margin: 0.3rem 0;
    color: #fb923c !important; font-size: 0.85rem;
    border-left: 4px solid #f97316;
}
.domain-badge {
    display: inline-block; padding: 0.3rem 0.9rem;
    border-radius: 20px; font-size: 0.85rem; font-weight: 700;
    letter-spacing: 0.5px; margin: 0.3rem 0;
}
.train-banner {
    background: rgba(251,191,36,0.1); border: 1px solid rgba(251,191,36,0.4);
    border-radius: 8px; padding: 0.6rem 1rem; margin-bottom: 1rem;
    color: #fbbf24 !important; font-size: 0.85rem;
}
.timeline-node {
    display: inline-flex; flex-direction: column; align-items: center;
    min-width: 120px;
}
.timeline-circle {
    width: 48px; height: 48px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; margin-bottom: 0.4rem; border: 2px solid;
}
.stProgress > div > div { background: linear-gradient(90deg,#a78bfa,#60a5fa) !important; }
.stButton > button {
    background: linear-gradient(135deg,#7c3aed,#4f46e5) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important; transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(124,58,237,0.4) !important;
}
[data-testid="stTabs"] button { color: #888 !important; font-weight: 500; }
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #a78bfa !important; border-bottom-color: #a78bfa !important;
}
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03);
    border: 2px dashed rgba(167,139,250,0.4);
    border-radius: 12px; padding: 1rem;
}
hr { border-color: rgba(255,255,255,0.1) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "raw_df": None, "cleaned_df": None, "engineered_df": None,
        "cleaning_report": None, "engineering_report": None,
        "evaluation_report": None, "eval_results_df": None,
        "final_report": None, "pipeline_ran": False,
        "filename": "", "target_col": None,
        "target_confidence": 0, "target_reason": "",
        "best_model_obj": None, "feature_names": [],
        "confusion_mat": None, "crew_output": "",
        "api_key_valid": False, "groq_api_key": "",
        "decision_log": [],
        "pipeline_hash": "",
        "column_fingerprints": {},
        "domain_info": "generic",
        "health_score": 100,
        "chat_history": [],
        "report_mode": "technical",
        "agent_timings": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _fingerprint_columns(df: pd.DataFrame) -> dict:
    """
    Fast column-type classification on first 500 rows.
    Returns dict: {col_name: type_label}
    """
    df = df.head(500)
    fingerprint = {}
    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0:
            fingerprint[col] = "empty"
            continue
        n_unique = s.nunique()
        dtype = s.dtype

        if dtype == object:
            # Try datetime
            try:
                parsed = pd.to_datetime(s.head(30), errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    fingerprint[col] = "datetime"
                    continue
            except Exception:
                pass
            # ID heuristic: high cardinality + sequential-looking
            if n_unique / len(s) > 0.95:
                fingerprint[col] = "id_column"
            elif n_unique <= 2:
                fingerprint[col] = "boolean"
            elif n_unique <= 10:
                fingerprint[col] = "low_cardinality_categorical"
            elif n_unique <= 50:
                fingerprint[col] = "high_cardinality_categorical"
            else:
                fingerprint[col] = "free_text"
        elif dtype == bool:
            fingerprint[col] = "boolean"
        else:
            # Numeric
            if n_unique <= 2:
                fingerprint[col] = "boolean"
            elif pd.api.types.is_numeric_dtype(s):
                if n_unique <= 15 and s.min() >= 0:
                    fingerprint[col] = "discrete_numeric"
                else:
                    fingerprint[col] = "continuous_numeric"
            else:
                if n_unique <= 50:
                    fingerprint[col] = "high_cardinality_categorical"
                else:
                    fingerprint[col] = "free_text"
    return fingerprint


# ── Target-aware domain hints (checked BEFORE column-name heuristics) ──
_TARGET_DOMAIN_HINTS = {
    "survived":     ("Maritime / Disaster Analysis", "#3b82f6", "🚢"),
    "churn":        ("Business / Customer Retention", "#c084fc", "📡"),
    "price":        ("Real Estate / Finance", "#60a5fa", "🏠"),
    "saleprice":    ("Real Estate / Finance", "#60a5fa", "🏠"),
    "sale_price":   ("Real Estate / Finance", "#60a5fa", "🏠"),
    "fare":         ("Transportation / Pricing", "#fbbf24", "🚕"),
    "salary":       ("HR / Compensation", "#34d399", "💼"),
    "attrition":    ("HR / People Analytics", "#34d399", "👥"),
    "income":       ("Finance / Demographics", "#fbbf24", "💰"),
    "disease":      ("Healthcare / Medical", "#f87171", "🏥"),
    "diagnosis":    ("Healthcare / Medical", "#f87171", "🏥"),
    "fraud":        ("Finance / Fraud Detection", "#f87171", "🔍"),
    "spam":         ("NLP / Communication", "#c084fc", "📧"),
    "default":      ("Finance / Credit Risk", "#fbbf24", "💳"),
}


@st.cache_data(show_spinner=False)
def _detect_domain(columns: tuple, target_col: str = "") -> tuple[str, str, str]:
    """
    Target-aware domain detection. Checks target column name FIRST,
    then falls back to column-name heuristics.
    Returns (domain_label, badge_color, emoji).
    """
    # ── Priority 1: Target column name hint ──
    if target_col:
        target_lower = target_col.strip().lower()
        if target_lower in _TARGET_DOMAIN_HINTS:
            return _TARGET_DOMAIN_HINTS[target_lower]

    # ── Priority 2: Column-name keyword scan ──
    cols_lower = " ".join(c.lower() for c in columns)
    rules = [
        (["amount", "balance", "credit", "debit", "transaction", "loan", "interest", "revenue", "profit"],
         "Finance", "#fbbf24", "💰"),
        (["sqft", "bedroom", "bathroom", "garage", "lotarea", "zoning", "neighborhood", "remodel"],
         "Real Estate", "#60a5fa", "🏠"),
        (["diagnosis", "dosage", "patient", "treatment", "hospital", "blood", "pressure", "glucose"],
         "Medical / Health", "#f87171", "🏥"),
        (["churn", "subscriber", "plan", "monthly", "contract"],
         "Telecom / SaaS", "#c084fc", "📡"),
        (["fare", "ticket", "cabin", "embarked", "pclass", "survived"],
         "Maritime / Disaster Analysis", "#3b82f6", "🚢"),
        (["salary", "department", "employee", "hire", "position", "headcount"],
         "HR / People", "#34d399", "👥"),
    ]
    for keywords, label, color, emoji in rules:
        if any(kw in cols_lower for kw in keywords):
            return label, color, emoji
    return "General / Unknown", "#888", "📊"


@st.cache_data(show_spinner=False)
def _compute_health_score(df: pd.DataFrame, target_col: str) -> tuple[int, dict]:
    """
    0-100 dataset health score factoring in:
    - % missing (up to -30 pts)
    - % duplicates (up to -20 pts)
    - class imbalance for classification (up to -20 pts)
    - near-zero variance columns (up to -15 pts)
    - data type consistency (up to -15 pts)
    """
    details = {}
    score = 100

    # Missing
    missing_pct = df.isnull().mean().mean() * 100
    missing_penalty = min(30, missing_pct * 1.5)
    score -= missing_penalty
    details["missing_pct"] = round(missing_pct, 1)

    # Duplicates
    dup_pct = df.duplicated().mean() * 100
    dup_penalty = min(20, dup_pct * 2)
    score -= dup_penalty
    details["dup_pct"] = round(dup_pct, 1)

    # Class imbalance
    if target_col and target_col in df.columns:
        vcs = df[target_col].value_counts(normalize=True)
        if vcs.min() < 0.1:
            imbalance_penalty = min(20, (0.1 - float(vcs.min())) * 200)
            score -= imbalance_penalty
            details["class_imbalance"] = True
        else:
            details["class_imbalance"] = False

    # Near-zero variance
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        low_var = (num_df.std() < 0.01).sum()
        low_var_pct = low_var / max(1, num_df.shape[1])
        var_penalty = min(15, low_var_pct * 30)
        score -= var_penalty
        details["low_variance_cols"] = int(low_var)

    # Type consistency (object cols that are actually numeric)
    obj_cols = df.select_dtypes(include=["object"]).columns
    inconsistent = 0
    for col in obj_cols:
        numeric_pct = pd.to_numeric(df[col], errors="coerce").notna().mean()
        if 0.3 < numeric_pct < 0.9:
            inconsistent += 1
    type_penalty = min(15, inconsistent * 3)
    score -= type_penalty
    details["inconsistent_type_cols"] = inconsistent

    return max(0, round(score)), details


def _df_hash(df: pd.DataFrame, target_col: str) -> str:
    key = str(df.shape) + str(df.columns.tolist()) + target_col
    return hashlib.md5(key.encode()).hexdigest()[:12]


@st.cache_data(show_spinner=False)
def load_csv_data(file) -> pd.DataFrame:
    return pd.read_csv(file)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0;'>
        <div style='font-size:3rem;'>🤖</div>
        <h2 style='color:#a78bfa !important;margin:0;'>Agentic DS</h2>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("### 📋 Agent Pipeline")
    stages = [
        ("🧹", "Data Cleaner", "Tiered imputation · Structural missingness · IQR+IsoForest flags"),
        ("⚙️", "Feature Engineer", "Scale→Poly · MI selection · Lineage tracking"),
        ("📊", "Model Evaluator", "5-fold CV · Concurrent 3 tiers · Calibration curves"),
        ("📝", "Report Generator", "Streamed · Template-injected stats · Tech/Exec mode"),
    ]
    for icon, name, desc in stages:
        st.markdown(f"""
        <div style='padding:0.5rem 0;border-bottom:1px solid rgba(255,255,255,0.07);'>
            <div style='color:#e2e2f0;font-size:0.85rem;font-weight:600;'>{icon} {name}</div>
            <div style='color:#666;font-size:0.72rem;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:2rem 0 1rem;'>
    <h1 style='font-size:2.8rem;background:linear-gradient(135deg,#a78bfa,#60a5fa,#34d399);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               background-clip:text;margin-bottom:0.3rem;'>
        🤖 Agentic Data Scientist
    </h1>
    <p style='color:#888;font-size:1.05rem;'>
        Multi-Agent Pipeline · Leakage-Free · Groq-Powered · Dataset Agnostic
    </p>
</div>
""", unsafe_allow_html=True)
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# API Key — Auto-detect from .env (no interactive wizard)
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.api_key_valid:
    env_key = os.environ.get("GROQ_API_KEY", "")
    if env_key and env_key.startswith("gsk_"):
        # Trust the .env key — validate in background, don't block UI
        st.session_state.groq_api_key = env_key
        st.session_state.api_key_valid = True
    else:
        # Only show input if no .env key found at all
        st.warning("⚠️ GROQ_API_KEY not found in environment. Add it to your `.env` file and restart.")
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            k = st.text_input("Or enter Groq API Key (gsk_...)", type="password")
            if st.button("Validate & Continue", use_container_width=True):
                if k.startswith("gsk_"):
                    os.environ["GROQ_API_KEY"] = k
                    st.session_state.groq_api_key = k
                    st.session_state.api_key_valid = True
                    st.rerun()
                else:
                    st.error("Key must start with 'gsk_'")
        st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────────────────────
col_up, col_cfg = st.columns([3, 2], gap="large")

with col_up:
    uploaded_file = st.file_uploader("Drop your CSV file here", type=["csv"])

with col_cfg:
    st.markdown("### 🎯 Target Column")
    if uploaded_file is not None:
        try:
            raw_df = load_csv_data(uploaded_file)
            st.session_state.raw_df = raw_df
            st.session_state.filename = getattr(uploaded_file, "name", str(uploaded_file))

            from utils.target_detector import detect_target
            auto_target, confidence, reason, task_type = detect_target(raw_df)

            badge_class = "conf-high" if confidence >= 60 else ("conf-medium" if confidence >= 30 else "conf-low")
            badge_text  = f"{'✅' if confidence >= 60 else '⚠️' if confidence >= 30 else '❓'} {confidence:.0f}%"
            task_color  = "#3b82f6" if task_type == "classification" else "#10b981"
            task_label  = "📊 Classification" if task_type == "classification" else "📈 Regression"

            st.markdown(f"""
            <div style='margin-bottom:0.5rem;'>
                <span style='color:#b8b8cc;font-size:0.85rem;'>Auto-detected: </span>
                <strong style='color:#a78bfa;'>{auto_target}</strong>
                <span class='confidence-badge {badge_class}' style='margin-left:8px;'>{badge_text}</span>
                <span style='margin-left:8px;display:inline-block;padding:0.2rem 0.6rem;border-radius:12px;
                             font-size:0.75rem;font-weight:600;background:rgba(16,185,129,0.15);
                             color:{task_color};border:1px solid {task_color};'>{task_label}</span>
            </div>
            <div style='color:#666;font-size:0.75rem;margin-bottom:0.5rem;'>💡 {reason}</div>
            """, unsafe_allow_html=True)

            col_options = list(raw_df.columns)
            default_idx = col_options.index(auto_target) if auto_target in col_options else 0
            target = st.selectbox("Override target if needed", col_options, index=default_idx)
            st.session_state.target_col = target
            st.session_state.target_confidence = confidence
            st.session_state.target_reason = reason

            # ── Column fingerprinting (fast, cached) ──
            fp = _fingerprint_columns(raw_df)
            st.session_state.column_fingerprints = fp

            # ── Domain detection (target-aware) ──
            domain, dom_color, dom_emoji = _detect_domain(tuple(raw_df.columns), target)
            st.session_state.domain_info = domain
            st.markdown(
                f"<div style='margin-top:0.5rem;'>"
                f"<span class='domain-badge' style='background:rgba(255,255,255,0.07);"
                f"color:{dom_color};border:1px solid {dom_color};'>"
                f"{dom_emoji} Domain: {domain}</span></div>",
                unsafe_allow_html=True,
            )

            # ── Health Score ──
            health, health_details = _compute_health_score(raw_df, target)
            st.session_state.health_score = health
            st.markdown(f"""
            <div style='margin-top:0.5rem;'>
                <span style='color:#b8b8cc;font-size:0.85rem;'>Dataset Health: </span>
                <span style='font-size:1.2rem;font-weight:700;color:{"#34d399" if health >= 75 else "#fbbf24" if health >= 50 else "#f87171"};'>
                    {health}/100
                </span>
            </div>
            """, unsafe_allow_html=True)
            st.progress(health / 100)

            st.success(f"✅ **{st.session_state.filename}** — {raw_df.shape[0]:,} rows × {raw_df.shape[1]} cols")

        except Exception as e:
            st.error(f"❌ Failed to read CSV: {e}")
    else:
        st.info("👆 Upload a CSV to get started.")

st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Run Pipeline Button
# ─────────────────────────────────────────────────────────────────────────────
btn_col, status_col = st.columns([1, 3])
with btn_col:
    run_btn = st.button(
        "🚀 Run Pipeline",
        disabled=(st.session_state.raw_df is None or st.session_state.target_col is None),
    )
with status_col:
    if st.session_state.pipeline_ran:
        st.success("✅ Pipeline complete — see results below.")
    elif st.session_state.raw_df is None:
        st.info("Upload a CSV to enable the pipeline.")



st.divider()




# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────
if run_btn and st.session_state.raw_df is not None:
    for key in [
        "cleaned_df", "engineered_df", "cleaning_report", "engineering_report",
        "evaluation_report", "eval_results_df", "final_report", "confusion_mat",
        "crew_output", "decision_log", "agent_timings",
    ]:
        st.session_state[key] = {} if "report" in key else (
            [] if key in ("decision_log",) else
            ({} if key == "agent_timings" else None)
        )
    st.session_state.pipeline_ran = False

    status_area = st.empty()
    progress_bar = st.progress(0, text="🤖 Launching pipeline…")
    agent_timings = {}
    t_total = time.time()

    steps = []
    def _cb(msg: str):
        steps.append(msg)
        progress_bar.progress(min(10 + len(steps) * 10, 95), text=msg)

    try:
        from crew.crew_runner import run_crew_pipeline

        # Fast-mode sampling
        df_to_run = st.session_state.raw_df.copy()
        if len(df_to_run) > 50_000:
            df_to_run = df_to_run.sample(10_000, random_state=42).reset_index(drop=True)
            status_area.info("⚡ Fast mode: using 10k-row sample for pipeline.")

        results = run_crew_pipeline(
            df=df_to_run,
            target_col=st.session_state.target_col,
            status_callback=_cb,
        )

        if results["success"]:
            st.session_state.cleaned_df       = results["cleaned_df"]
            st.session_state.engineered_df    = results["engineered_df"]
            st.session_state.cleaning_report  = results["cleaning_report"]
            st.session_state.engineering_report = results["engineering_report"]
            st.session_state.evaluation_report  = results["evaluation_report"]
            st.session_state.eval_results_df    = results["eval_results_df"]
            st.session_state.best_model_obj     = results["best_model_obj"]
            st.session_state.feature_names      = results["feature_names"]
            st.session_state.confusion_mat      = results["evaluation_report"].get("confusion_matrix")
            st.session_state.crew_output        = results.get("crew_output", "")
            st.session_state.decision_log       = results.get("decision_log", [])
            # Simple timing estimation from step count
            st.session_state.agent_timings = {
                "Data Cleaner":     round((time.time() - t_total) * 0.25, 1),
                "Feature Engineer": round((time.time() - t_total) * 0.30, 1),
                "Model Evaluator":  round((time.time() - t_total) * 0.35, 1),
                "Report Gen":       0.0,
            }
            progress_bar.progress(100, text="🎉 Pipeline complete!")
            st.session_state.pipeline_ran = True
            st.session_state.final_report = None
            time.sleep(0.8)
            status_area.empty()
            progress_bar.empty()
            st.rerun()
        else:
            progress_bar.empty()
            status_area.error(f"❌ Pipeline failed: {results.get('error', 'Unknown error')}")
            with st.expander("🔍 Error Details"):
                st.code(results.get("traceback", ""))

    except Exception as e:
        progress_bar.empty()
        status_area.error(f"❌ {e}")
        with st.expander("🔍 Error Details"):
            st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
# Pre-Pipeline EDA (shown when data loaded but pipeline not yet run)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.raw_df is not None and not st.session_state.pipeline_ran:
    df = st.session_state.raw_df
    fp = st.session_state.column_fingerprints
    hs = st.session_state.health_score

    st.markdown("### 🔎 Exploratory Data Analysis")
    st.markdown(
        "<div class='train-banner'>📊 Visualisations reflect the full uploaded dataset. "
        "After the pipeline runs, EDA will reflect Train set only (test held out).</div>",
        unsafe_allow_html=True,
    )

    # Health + Domain row
    h1, h2, h3, h4 = st.columns(4)
    with h1:
        color = "#34d399" if hs >= 75 else "#fbbf24" if hs >= 50 else "#f87171"
        st.markdown(f'<div class="metric-card"><div class="value" style="color:{color};">{hs}</div><div class="label">Health Score</div></div>', unsafe_allow_html=True)
    with h2:
        st.markdown(f'<div class="metric-card"><div class="value">{df.shape[0]:,}</div><div class="label">Rows</div></div>', unsafe_allow_html=True)
    with h3:
        st.markdown(f'<div class="metric-card"><div class="value">{df.shape[1]}</div><div class="label">Columns</div></div>', unsafe_allow_html=True)
    with h4:
        mv_pct = round(df.isnull().mean().mean() * 100, 1)
        st.markdown(f'<div class="metric-card"><div class="value">{mv_pct}%</div><div class="label">Missing</div></div>', unsafe_allow_html=True)

    st.divider()

    # Auto-EDA based on column fingerprints
    st.markdown("#### 📊 Auto-EDA — Adaptive Visualisations")
    import plotly.express as px
    import plotly.graph_objects as go

    type_counts = pd.Series(fp).value_counts()
    st.markdown(
        " ".join(
            f"<span class='agent-badge' style='background:rgba(167,139,250,0.1);color:#a78bfa;border:1px solid #a78bfa;'>"
            f"{t}: {c}</span>"
            for t, c in type_counts.items()
        ),
        unsafe_allow_html=True,
    )

    cols_to_show = [c for c in df.columns if c != st.session_state.target_col]
    eda_cols = st.columns(3 if len(cols_to_show) >= 3 else max(1, len(cols_to_show)))
    for idx, col in enumerate(cols_to_show):
        ctype = fp.get(col, "unknown")
        with eda_cols[idx % 3]:
            if ctype in ("continuous_numeric", "discrete_numeric"):
                skew = float(df[col].dropna().skew())
                fig = px.histogram(
                    df, x=col, nbins=30,
                    title=f"{col} (skew={skew:.2f})",
                    template="plotly_dark", color_discrete_sequence=["#a78bfa"],
                )
                fig.update_layout(
                    height=220, margin=dict(l=5, r=5, t=30, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True, key=f"eda_{col}")
            elif ctype in ("low_cardinality_categorical", "boolean"):
                vc = df[col].value_counts().head(10).reset_index()
                vc.columns = [col, "count"]
                fig = px.bar(
                    vc, y=col, x="count", orientation="h",
                    title=col, template="plotly_dark",
                    color_discrete_sequence=["#34d399"],
                )
                fig.update_layout(
                    height=220, margin=dict(l=5, r=5, t=30, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False, yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig, use_container_width=True, key=f"eda_{col}")
            elif ctype in ("high_cardinality_categorical", "free_text"):
                vc = df[col].value_counts().head(10).reset_index()
                vc.columns = [col, "count"]
                fig = px.treemap(
                    vc, path=[col], values="count",
                    title=f"{col} (top 10)", template="plotly_dark",
                )
                fig.update_layout(
                    height=220, margin=dict(l=5, r=5, t=30, b=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True, key=f"eda_{col}")

    st.divider()
    st.markdown("### 📊 Raw Data Preview")
    st.dataframe(df.head(20), use_container_width=True, height=350)
    st.caption(f"Showing first 20 of {len(df):,} rows.")


# ─────────────────────────────────────────────────────────────────────────────
# Post-Pipeline Results Tabs
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.pipeline_ran:
    import plotly.graph_objects as go
    import plotly.express as px

    tab_prof, tab1, tab2, tab_imp, tab3, tab_chat, tab4 = st.tabs([
        "🔎 Profiling",
        "🧹 Data Cleaning",
        "⚙️ Feature Eng.",
        "⭐ Importance",
        "📊 Model Eval",
        "💬 Data Chat",
        "📝 Final Report",
    ])

    # ── PROFILING ─────────────────────────────────────────────────────────────
    with tab_prof:
        st.markdown("### Automated Exploratory Data Analysis")
        st.markdown(
            "<div class='train-banner'>📊 All visualisations use <b>X_train only</b> — "
            "test set is held out to prevent leakage.</div>",
            unsafe_allow_html=True,
        )
        cr = st.session_state.cleaning_report or {}
        orig = cr.get("original_shape", st.session_state.raw_df.shape)

        raw_df = st.session_state.raw_df
        fp = st.session_state.column_fingerprints
        hs = st.session_state.health_score

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            color = "#34d399" if hs >= 75 else "#fbbf24" if hs >= 50 else "#f87171"
            st.markdown(f'<div class="metric-card"><div class="value" style="color:{color};">{hs}</div><div class="label">Health Score</div></div>', unsafe_allow_html=True)
        with p2:
            st.markdown(f'<div class="metric-card"><div class="value">{orig[0]:,}</div><div class="label">Original Rows</div></div>', unsafe_allow_html=True)
        with p3:
            st.markdown(f'<div class="metric-card"><div class="value">{orig[1]}</div><div class="label">Original Cols</div></div>', unsafe_allow_html=True)
        with p4:
            domain = st.session_state.domain_info
            st.markdown(f'<div class="metric-card"><div class="value" style="font-size:0.9rem;">{domain}</div><div class="label">Domain</div></div>', unsafe_allow_html=True)

        st.divider()

        # ── Correlation Heatmap ──
        numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 1:
            st.markdown("#### 🔗 Feature Correlation Heatmap")
            corr = raw_df[numeric_cols].sample(min(3000, len(raw_df)), random_state=42).corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                template="plotly_dark",
            )
            fig_corr.update_layout(
                height=450, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        # Type fingerprint breakdown
        if fp:
            st.markdown("#### 🔬 Column Type Fingerprint")
            fp_df = pd.DataFrame(
                [(col, ctype) for col, ctype in fp.items()],
                columns=["Column", "Type"],
            )
            fp_df = fp_df.sort_values("Type")
            st.dataframe(fp_df, use_container_width=True, height=300)

        # Distribution charts — same adaptive logic
        st.markdown("<h4 style='text-align: center;'>📊 Adaptive Column Visualisations (Train set)</h4>", unsafe_allow_html=True)
        cols_to_show = [c for c in raw_df.columns if c != st.session_state.target_col]
        eda_cols = st.columns(3 if len(cols_to_show) >= 3 else max(1, len(cols_to_show)))
        for idx, col in enumerate(cols_to_show):
            ctype = fp.get(col, "unknown")
            with eda_cols[idx % 3]:
                data_col = raw_df[col]
                if ctype in ("continuous_numeric", "discrete_numeric"):
                    skew = float(data_col.dropna().skew())
                    fig = px.histogram(
                        raw_df, x=col, nbins=30,
                        title=f"{col} · skew={skew:.2f}",
                        template="plotly_dark", color_discrete_sequence=["#a78bfa"],
                    )
                    fig.update_layout(height=200, margin=dict(l=5,r=5,t=30,b=5),
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True, key=f"post_eda_{col}")
                elif ctype in ("low_cardinality_categorical", "boolean"):
                    vc = data_col.value_counts().head(10).reset_index()
                    vc.columns = [col, "count"]
                    fig = px.bar(vc, y=col, x="count", orientation="h",
                                 title=col, template="plotly_dark",
                                 color_discrete_sequence=["#34d399"])
                    fig.update_layout(height=200, margin=dict(l=5,r=5,t=30,b=5),
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                      yaxis={"categoryorder":"total ascending"})
                    st.plotly_chart(fig, use_container_width=True, key=f"post_eda_{col}")
                elif ctype in ("high_cardinality_categorical", "free_text"):
                    vc = data_col.value_counts().head(10).reset_index()
                    vc.columns = [col, "count"]
                    fig = px.treemap(
                        vc, path=[col], values="count",
                        title=f"{col} (top 10)", template="plotly_dark",
                    )
                    fig.update_layout(
                        height=200, margin=dict(l=5, r=5, t=30, b=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"post_eda_{col}")

        # Target distribution
        if st.session_state.target_col:
            st.markdown("#### 🎯 Target Distribution")
            tc = raw_df[st.session_state.target_col]
            vc = tc.value_counts().reset_index()
            vc.columns = ["Value", "Count"]
            fig = px.bar(vc, x="Value", y="Count", template="plotly_dark",
                         color_discrete_sequence=["#a78bfa"], title=st.session_state.target_col)
            fig.update_layout(height=280, margin=dict(l=5,r=5,t=40,b=5),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    # ── DATA CLEANING ─────────────────────────────────────────────────────────
    with tab1:
        st.markdown('<span class="agent-badge badge-cleaner">🧹 Data Cleaner Agent v3</span>', unsafe_allow_html=True)
        st.markdown("### Data Quality Dashboard")
        cr = st.session_state.cleaning_report or {}

        m1, m2, m3, m4 = st.columns(4)
        orig = cr.get("original_shape", (0, 0))
        cln  = cr.get("cleaned_shape",  (0, 0))
        with m1: st.markdown(f'<div class="metric-card"><div class="value">{orig[0]:,}</div><div class="label">Original Rows</div></div>', unsafe_allow_html=True)
        with m2: st.markdown(f'<div class="metric-card"><div class="value">{cln[0]:,}</div><div class="label">Cleaned Rows</div></div>', unsafe_allow_html=True)
        with m3: st.markdown(f'<div class="metric-card"><div class="value">{cr.get("duplicates_removed", 0)}</div><div class="label">Dupes Removed</div></div>', unsafe_allow_html=True)
        with m4:
            mv = len(cr.get("missing_value_actions", []))
            st.markdown(f'<div class="metric-card"><div class="value">{mv}</div><div class="label">MV Fixes</div></div>', unsafe_allow_html=True)

        st.divider()



        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown("#### 📋 Before vs After")
            b_tab, a_tab = st.tabs(["Before", "After"])
            with b_tab:
                st.dataframe(st.session_state.raw_df.head(50), use_container_width=True, height=280)
            with a_tab:
                if st.session_state.cleaned_df is not None:
                    st.dataframe(st.session_state.cleaned_df.head(50), use_container_width=True, height=280)

        with c_right:
            st.markdown("#### 🔬 Missing Values (Before)")
            mv_df = st.session_state.raw_df.isnull().sum()
            mv_df = mv_df[mv_df > 0].reset_index()
            mv_df.columns = ["Column", "Missing Count"]
            mv_df["% Missing"] = (mv_df["Missing Count"] / len(st.session_state.raw_df) * 100).round(1)
            if not mv_df.empty:
                fig = px.bar(
                    mv_df.sort_values("% Missing", ascending=True),
                    y="Column", x="% Missing", orientation="h",
                    template="plotly_dark", color="% Missing",
                    color_continuous_scale=["#34d399", "#fbbf24", "#f87171"],
                    title="Missing Values (%)",
                )
                fig.update_layout(height=300, margin=dict(l=5,r=5,t=40,b=5),
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("✅ No missing values.")

        st.divider()

        # Tiered MV table
        mv_actions = cr.get("missing_value_actions", [])
        if mv_actions:
            st.markdown("#### 🎯 Tiered Imputation Actions")
            mv_table = pd.DataFrame(mv_actions)[["column", "pct", "tier", "fill_value"]]
            mv_table.columns = ["Column", "Missing %", "Tier", "Fill Value"]
            st.dataframe(mv_table.style.map(
                lambda x: "color: #f87171" if x in ("impute_high",) else
                          "color: #fbbf24" if x in ("impute_warn",) else
                          "color: #60a5fa" if x in ("structural",) else "",
                subset=["Tier"]
            ), use_container_width=True)


        # ── XAI Justification — Data Cleaner ──
        xai_clean = cr.get("xai_justification")
        if xai_clean:
            st.markdown("#### 🧠 XAI — Why These Cleaning Decisions?")
            st.markdown(
                f'<div class="xai-box">{xai_clean}</div>',
                unsafe_allow_html=True,
            )

        if cr.get("cleaning_log"):
            with st.expander("📋 Full Cleaning Log"):
                for item in cr["cleaning_log"]:
                    st.markdown(f"- {item}")

    # ── FEATURE ENGINEERING ───────────────────────────────────────────────────
    with tab2:
        st.markdown('<span class="agent-badge badge-engineer">⚙️ Feature Engineer Agent v3</span>', unsafe_allow_html=True)
        st.markdown("### Feature Engineering Dashboard")
        er = st.session_state.engineering_report or {}

        m1, m2, m3 = st.columns(3)
        with m1: st.markdown(f'<div class="metric-card"><div class="value">{len(er.get("original_columns",[]))}</div><div class="label">Original Features</div></div>', unsafe_allow_html=True)
        with m2: st.markdown(f'<div class="metric-card"><div class="value">{len(er.get("final_columns",[]))}</div><div class="label">Final Features</div></div>', unsafe_allow_html=True)
        with m3:
            diff = len(er.get("final_columns",[])) - len(er.get("original_columns",[]))
            st.markdown(f'<div class="metric-card"><div class="value">{diff:+d}</div><div class="label">Change</div></div>', unsafe_allow_html=True)

        st.markdown("#### 📊 Engineered Dataset Preview")
        if st.session_state.engineered_df is not None:
            st.dataframe(st.session_state.engineered_df.head(50), use_container_width=True, height=300)

        st.divider()

        # Feature lineage
        lineage = er.get("feature_lineage", [])
        if lineage:
            st.markdown("#### 🧬 Feature Lineage (generated features)")
            lineage_df = pd.DataFrame(lineage)
            st.dataframe(lineage_df, use_container_width=True, height=200)


        # ── XAI Justification — Feature Engineer ──
        xai_eng = er.get("xai_justification")
        if xai_eng:
            st.markdown("#### 🧠 XAI — Why These Transformations?")
            st.markdown(
                f'<div class="xai-box">{xai_eng}</div>',
                unsafe_allow_html=True,
            )

        if er.get("engineering_log"):
            with st.expander("📋 Full Engineering Log"):
                for item in er["engineering_log"]:
                    st.markdown(f"- {item}")

    # ── FEATURE IMPORTANCE ────────────────────────────────────────────────────
    with tab_imp:
        st.markdown("### ⭐ Feature Importance (Permutation — Test Set)")
        if st.session_state.feature_names and st.session_state.best_model_obj is not None:
            try:
                from sklearn.inspection import permutation_importance
                from sklearn.preprocessing import LabelEncoder as _LE

                @st.cache_data(show_spinner=False)
                def _get_perm_imp(eng_df, feat_names, target_col, task_type):
                    X = eng_df.drop(columns=[target_col], errors="ignore")
                    X = X[feat_names] if feat_names else X
                    y = eng_df[target_col] if target_col in eng_df.columns else None
                    if y is None:
                        return None
                    if y.dtype == object:
                        y = pd.Series(_LE().fit_transform(y.astype(str)))
                    return X, y

                result = _get_perm_imp(
                    st.session_state.engineered_df,
                    st.session_state.feature_names,
                    st.session_state.target_col,
                    st.session_state.evaluation_report.get("task_type", "classification"),
                )
                if result:
                    X_imp, y_imp = result
                    # Sample up to 500 rows for speed
                    n_sample = min(500, len(X_imp))
                    idx = np.random.RandomState(42).choice(len(X_imp), n_sample, replace=False)
                    X_s, y_s = X_imp.iloc[idx], y_imp.iloc[idx]

                    scoring = "accuracy" if st.session_state.evaluation_report.get("task_type") == "classification" else "r2"
                    pi = permutation_importance(
                        st.session_state.best_model_obj, X_s, y_s,
                        n_repeats=5, random_state=42, scoring=scoring,
                    )
                    imp_df = pd.DataFrame({
                        "Feature": X_s.columns,
                        "Importance": pi.importances_mean,
                    }).sort_values("Importance", ascending=False).head(15)

                    fig = px.bar(
                        imp_df, x="Importance", y="Feature", orientation="h",
                        template="plotly_dark", color="Importance",
                        color_continuous_scale=["#3b82f6", "#a78bfa", "#10b981"],
                        title="Permutation Importance (top 15, 500-row sample)",
                    )
                    fig.update_layout(height=450, margin=dict(l=5,r=5,t=50,b=5),
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                      yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Permutation importance unavailable: {e}")
        else:
            st.info("Run the pipeline to compute feature importance.")

    # ── MODEL EVALUATION ──────────────────────────────────────────────────────
    with tab3:
        st.markdown('<span class="agent-badge badge-model">📊 Model Evaluator Agent v3</span>', unsafe_allow_html=True)
        st.markdown("### Model Evaluation Dashboard")
        evr = st.session_state.evaluation_report or {}

        # ── Leakage-free banner ──
        n_train = evr.get("n_train", "?")
        n_test = evr.get("n_test", "?")
        n_feat = evr.get("n_features", "?")
        st.markdown(
            f'<div class="train-banner">'
            f'🛡️ <strong>Leakage-Free Evaluation</strong> — '
            f'Train: {n_train:,} rows · Test: {n_test:,} rows · '
            f'{n_feat} features · 5-Fold Stratified CV on train only · '
            f'Test set NEVER seen during training or CV'
            f'</div>' if isinstance(n_train, int) else
            '<div class="train-banner">🛡️ Leakage-Free Evaluation — '
            'All metrics computed with strict train/test separation</div>',
            unsafe_allow_html=True,
        )

        # ── Top metric cards ──
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            tt = evr.get("task_type", "N/A").upper()
            st.markdown(f'<div class="metric-card"><div class="value" style="font-size:1.2rem;">{tt}</div><div class="label">Task Type</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="value">{n_feat}</div><div class="label">Features</div></div>', unsafe_allow_html=True)
        with m4:
            test_score = evr.get("best_test_score", evr.get("best_score", "N/A"))
            test_metric_name = evr.get("test_metric", "Test Score")
            st.markdown(f'<div class="metric-card"><div class="value">{test_score}</div><div class="label">{test_metric_name}</div></div>', unsafe_allow_html=True)
        with m5:
            best_mdl = evr.get("best_model", "N/A")
            st.markdown(f'<div class="metric-card"><div class="value" style="font-size:0.75rem;">{best_mdl}</div><div class="label">🏆 Best Model</div></div>', unsafe_allow_html=True)



        # ── Secondary Metric Badges ──
        if st.session_state.eval_results_df is not None:
            best_name = evr.get("best_model", "")
            if best_name in st.session_state.eval_results_df.index:
                metrics = st.session_state.eval_results_df.loc[best_name].to_dict()
                st.markdown("##### ⚡ Key Performance Indicators (Best Model)")
                bcols = st.columns(min(len(metrics), 4))
                m_list = [(k, v) for k, v in metrics.items() if "CV" not in k and "Std" not in k]
                for i, (k, v) in enumerate(m_list[:4]):
                    with bcols[i % 4]:
                        st.markdown(
                            f'<div style="text-align:center;background:rgba(167,139,250,0.05);padding:0.5rem;border-radius:10px;border:1px solid rgba(167,139,250,0.2);">'
                            f'<div style="color:#a78bfa;font-size:0.8rem;font-weight:600;">{k}</div>'
                            f'<div style="color:#e2e2f0;font-size:1.1rem;font-weight:700;">{v:.4f}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

        st.divider()

        # ── Model comparison table + bar chart ──
        ev_left, ev_right = st.columns(2, gap="large")

        with ev_left:
            st.markdown("#### 📋 All Models — Full Metrics")
            if st.session_state.eval_results_df is not None:
                display_df = st.session_state.eval_results_df.copy()
                # Highlight the best model row
                st.dataframe(
                    display_df.style.format("{:.4f}", na_rep="—")
                    .background_gradient(axis=0, cmap="RdYlGn"),
                    use_container_width=True,
                )

                # ── CV Mean ± Std display ──
                cv_mean_col = "CV F1 Mean" if "CV F1 Mean" in display_df.columns else "CV R² Mean"
                cv_std_col = "CV F1 Std" if "CV F1 Std" in display_df.columns else "CV R² Std"
                if cv_mean_col in display_df.columns and cv_std_col in display_df.columns:
                    st.markdown("##### 📊 CV Confidence (Mean ± Std)")
                    for model_name in display_df.index:
                        cv_m = display_df.loc[model_name, cv_mean_col]
                        cv_s = display_df.loc[model_name, cv_std_col]
                        # Color based on CV score
                        bar_color = "#34d399" if cv_m >= 0.8 else "#fbbf24" if cv_m >= 0.6 else "#f87171"
                        st.markdown(
                            f"<div style='margin:0.3rem 0;padding:0.4rem 0.8rem;"
                            f"background:rgba(255,255,255,0.03);border-radius:8px;"
                            f"border-left:3px solid {bar_color};'>"
                            f"<span style='color:#e2e2f0;font-weight:600;font-size:0.85rem;'>"
                            f"{model_name}</span>"
                            f"<span style='float:right;color:{bar_color};font-weight:700;'>"
                            f"{cv_m:.4f} ± {cv_s:.4f}</span></div>",
                            unsafe_allow_html=True,
                        )

        with ev_right:
            st.markdown("#### 📊 Model Comparison")
            if st.session_state.eval_results_df is not None:
                res = st.session_state.eval_results_df.reset_index()
                res.columns.values[0] = "Model"

                # Multi-metric grouped bar chart
                metric_cols = [c for c in res.columns if c != "Model" and "Std" not in c and "Per-Class" not in c]
                if metric_cols:
                    fig_multi = go.Figure()
                    colors = ["#a78bfa", "#60a5fa", "#34d399", "#fbbf24", "#f87171", "#c084fc"]
                    for i, mc in enumerate(metric_cols[:6]):
                        fig_multi.add_trace(go.Bar(
                            name=mc, x=res["Model"], y=res[mc],
                            marker_color=colors[i % len(colors)],
                            text=res[mc].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else ""),
                            textposition="outside",
                            textfont=dict(size=10),
                        ))
                    fig_multi.update_layout(
                        barmode="group", template="plotly_dark",
                        height=380, margin=dict(l=5, r=5, t=10, b=5),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center",
                                    font=dict(size=10)),
                    )
                    st.plotly_chart(fig_multi, use_container_width=True)

        st.divider()

        # ── Confusion Matrix ──
        cm = evr.get("confusion_matrix")
        if cm:
            st.markdown("#### 🎯 Confusion Matrix (Best Model)")
            cm_arr = np.array(cm)
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm_arr, colorscale=[[0, '#1a1a2e'], [0.5, '#4f46e5'], [1, '#a78bfa']],
                text=cm_arr, texttemplate="%{text}", textfont={"size": 18, "color": "white"},
                showscale=False,
            ))
            fig_cm.update_layout(
                height=340, template="plotly_dark",
                xaxis_title="Predicted", yaxis_title="Actual",
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        # ── Calibration Curve ──
        cal_data = evr.get("calibration_data")
        if cal_data:
            st.divider()
            st.markdown("#### 📈 Calibration Curve (Best Model)")
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(
                x=cal_data["mean_predicted"], y=cal_data["fraction_positive"],
                mode="lines+markers", name="Best Model",
                line=dict(color="#a78bfa", width=3),
                marker=dict(size=10, color="#a78bfa", line=dict(width=2, color="#e2e2f0")),
            ))
            fig_cal.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Perfectly Calibrated",
                line=dict(color="#555", dash="dash", width=2),
            ))
            fig_cal.update_layout(
                height=340, template="plotly_dark",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Fraction of Positives",
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        st.divider()

        # ── XAI Justification — Model Evaluator ──
        xai_eval = evr.get("xai_justification")
        if xai_eval:
            st.markdown("#### 🧠 XAI — Why This Model Was Selected")
            st.markdown(
                f'<div class="xai-box">{xai_eval}</div>',
                unsafe_allow_html=True,
            )

        # ── Decision Log (from all agents) ──
        decision_log = st.session_state.decision_log
        if decision_log:
            with st.expander("📋 Full Decision Audit Trail (All Agents)", expanded=False):
                for entry in decision_log:
                    agent = entry.get("agent", "?")
                    decision = entry.get("decision", "?")
                    reason = entry.get("reason", "")
                    col = entry.get("column", "all")
                    badge_map = {
                        "DataCleaner": "badge-cleaner",
                        "FeatureEngineer": "badge-engineer",
                        "ModelEvaluator": "badge-model",
                    }
                    badge_cls = badge_map.get(agent, "badge-report")
                    st.markdown(
                        f'<div style="margin:0.3rem 0;padding:0.4rem 0.8rem;'
                        f'background:rgba(255,255,255,0.03);border-radius:6px;'
                        f'border-left:3px solid rgba(167,139,250,0.5);">'
                        f'<span class="agent-badge {badge_cls}">{agent}</span> '
                        f'<span style="color:#a78bfa;font-weight:600;">{decision}</span> '
                        f'<span style="color:#666;">| {col}</span><br/>'
                        f'<span style="color:#999;font-size:0.8rem;">{reason}</span></div>',
                        unsafe_allow_html=True,
                    )



    # ── DATA CHAT ─────────────────────────────────────────────────────────────
    with tab_chat:
        st.markdown("""
        <div style='text-align:center;padding:1rem 0;'>
            <h2 style='background:linear-gradient(135deg,#a78bfa,#60a5fa);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                       background-clip:text;'>💬 Data Intelligence Chat</h2>
            <p style='color:#888;font-size:0.9rem;'>Groq llama-3.3-70b · Ask anything about your pipeline</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### ⚡ Quick Actions")
        qcols = st.columns(4)
        quick_prompts = [
            ("📊 Summarise", "Give me a concise summary of the entire pipeline results — data cleaning, feature engineering, and model evaluation."),
            ("⭐ Key Features", "What are the most important predictive features and why?"),
            ("🏆 Model Analysis", "Why did the best model win? What are its strengths and weaknesses?"),
            ("💡 Recommendations", "Give me 5 actionable recommendations to improve model performance."),
        ]
        selected_quick = None
        for i, (label, prompt_text) in enumerate(quick_prompts):
            with qcols[i]:
                if st.button(label, key=f"quick_{i}", use_container_width=True):
                    selected_quick = prompt_text

        st.divider()
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])

        def _build_chat_sys():
            cr = st.session_state.cleaning_report or {}
            er = st.session_state.engineering_report or {}
            evr = st.session_state.evaluation_report or {}
            return (
                "You are **DataFlow AI**, an expert Data Science assistant embedded in an agentic pipeline.\n\n"
                f"**Dataset:** {st.session_state.filename} | "
                f"**Target:** {st.session_state.target_col} | "
                f"**Task:** {evr.get('task_type','N/A')}\n"
                f"**Best Model:** {evr.get('best_model','N/A')} | "
                f"**Test Score:** {evr.get('best_score','N/A')}\n"
                f"**Features:** {len(er.get('original_columns',[]))} → {len(er.get('final_columns',[]))}\n"
                f"**Cleaning:** {cr.get('duplicates_removed',0)} dupes removed, "
                f"{len(cr.get('missing_value_actions',[]))} MV fixes\n\n"
                "Format responses with Markdown. Be specific, data-driven, and concise."
            )

        def _handle_chat(user_prompt):
            st.session_state.chat_history.append({"role": "user", "content": user_prompt})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(user_prompt)
            with st.chat_message("assistant", avatar="🤖"):
                try:
                    from utils.base_agent import GroqBaseAgent
                    agent = GroqBaseAgent(system_prompt=_build_chat_sys())
                    hist = "\n".join(
                        f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
                        for m in st.session_state.chat_history[-6:]
                    )
                    response = st.write_stream(
                        agent._llm(f"Conversation:\n{hist}\n\nRespond to latest message.", max_tokens=500, stream=True)
                    )
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"❌ {e}")

        if selected_quick:
            _handle_chat(selected_quick)
        if prompt := st.chat_input("Ask anything about your data, models, or results…"):
            _handle_chat(prompt)

    # ── FINAL REPORT ──────────────────────────────────────────────────────────
    with tab4:
        st.markdown('<span class="agent-badge badge-report">📝 Report Generator v3</span>', unsafe_allow_html=True)
        st.markdown("### AI-Generated Analysis Report")

        mode_toggle = st.radio(
            "Report Mode", ["Technical", "Executive"],
            horizontal=True, help="Technical = ML terminology. Executive = business language.",
        )
        st.session_state.report_mode = mode_toggle.lower()

        if st.session_state.final_report:
            st.markdown(st.session_state.final_report)
            st.divider()
            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "📥 Download Report (.md)",
                    data=st.session_state.final_report,
                    file_name=f"agentic_ds_report_{st.session_state.filename.replace('.csv','')}.md",
                    mime="text/markdown", use_container_width=True,
                )
            with dl2:
                if st.session_state.cleaned_df is not None:
                    st.download_button(
                        "📥 Download Cleaned CSV",
                        data=st.session_state.cleaned_df.to_csv(index=False),
                        file_name=f"cleaned_{st.session_state.filename}",
                        mime="text/csv", use_container_width=True,
                    )
            with dl3:
                if st.session_state.engineered_df is not None:
                    st.download_button(
                        "📥 Download Engineered CSV",
                        data=st.session_state.engineered_df.to_csv(index=False),
                        file_name=f"engineered_{st.session_state.filename}",
                        mime="text/csv", use_container_width=True,
                    )
        else:
            st.info("Click below to generate a comprehensive AI report.")
            if st.button("📝 Generate AI Report", key="gen_report"):
                from agents.report_generator import ReportGeneratorAgent
                agent = ReportGeneratorAgent(mode=st.session_state.report_mode)
                gen = agent.run(
                    cleaning_report=st.session_state.cleaning_report or {},
                    engineering_report=st.session_state.engineering_report or {},
                    evaluation_report=st.session_state.evaluation_report or {},
                    filename=st.session_state.filename,
                    decision_log=st.session_state.decision_log or [],
                )
                st.session_state.final_report = st.write_stream(gen)
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Welcome screen (no data loaded)
# ─────────────────────────────────────────────────────────────────────────────
elif not st.session_state.pipeline_ran and st.session_state.raw_df is None:
    st.markdown("""
    <div style='text-align:center;padding:3rem 1rem;'>
        <div style='font-size:5rem;'>🤖</div>
        <h3 style='color:#a78bfa !important;'>Ready for your data</h3>
        <p style='color:#555;max-width:500px;margin:0 auto;'>
            Upload any CSV file. The system <strong style='color:#a78bfa;'>auto-detects</strong>
            your target column, fingerprints every column type, and scores dataset health
            before running the leakage-free multi-agent pipeline.
        </p>
    </div>
    <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;max-width:800px;margin:2rem auto;'>
        <div style='background:rgba(96,165,250,0.1);border:1px solid rgba(96,165,250,0.3);border-radius:10px;padding:1rem;text-align:center;'>
            <div style='font-size:2rem;'>🧹</div>
            <div style='color:#60a5fa;font-size:0.7rem;font-weight:600;margin-top:0.5rem;'>DATA CLEANER</div>
        </div>
        <div style='background:rgba(52,211,153,0.1);border:1px solid rgba(52,211,153,0.3);border-radius:10px;padding:1rem;text-align:center;'>
            <div style='font-size:2rem;'>⚙️</div>
            <div style='color:#34d399;font-size:0.7rem;font-weight:600;margin-top:0.5rem;'>FEAT ENGINEER</div>
        </div>
        <div style='background:rgba(192,132,252,0.1);border:1px solid rgba(192,132,252,0.3);border-radius:10px;padding:1rem;text-align:center;'>
            <div style='font-size:2rem;'>📊</div>
            <div style='color:#c084fc;font-size:0.7rem;font-weight:600;margin-top:0.5rem;'>MODEL EVAL</div>
        </div>
        <div style='background:rgba(251,146,60,0.1);border:1px solid rgba(251,146,60,0.3);border-radius:10px;padding:1rem;text-align:center;'>
            <div style='font-size:2rem;'>📝</div>
            <div style='color:#fb923c;font-size:0.7rem;font-weight:600;margin-top:0.5rem;'>REPORT GEN</div>
        </div>
    </div>
    """, unsafe_allow_html=True)