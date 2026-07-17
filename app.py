# ==============================================================================
#  CliniTrust — Explainable AI for Heart Disease Prediction
#  Building Trust in Medical AI through Explainable Intelligence
#
#  Author : Aditya Mohan  |  B.Tech Computer Science  |  KIET Group of Institutions
#
#  A single-file premium research demonstration platform (Streamlit).
#  Run:  pip install streamlit  &&  streamlit run app.py
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import datetime

# ------------------------------------------------------------------------------
# 0. PAGE CONFIG
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="CliniTrust — Explainable Medical AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# 1. RESEARCH DATA — single source of truth
# ------------------------------------------------------------------------------
FIGURES = {
    "shap_summary":    "https://www.genspark.ai/api/files/s/MgcsYAQb",
    "global_concord":  "https://www.genspark.ai/api/files/s/6rAD7ysH",
    "cir_breakdown":   "https://www.genspark.ai/api/files/s/VbDIm14z",
    "subgroup_fair":   "https://www.genspark.ai/api/files/s/CWyWUo6x",
    "method_compare":  "https://www.genspark.ai/api/files/s/pbUF0pA8",
    "stability":       "https://www.genspark.ai/api/files/s/GF6cSTgB",
}

METRICS = {
    "accuracy":      "86.67%",
    "roc_auc":       "0.9453",
    "cv_auc":        "0.8962",
    "concordance":   "0.9396",
    "stability":     "0.9179",
    "cir":           "1.7%",
}

CONTRIBUTIONS = [
    ("01", "Global Clinical Concordance",
     "Measures how strongly the model's global SHAP feature ranking agrees with a "
     "literature-derived clinical importance ranking. Achieved Spearman ρ = 0.9396.",
     "Validation"),
    ("02", "Patient-Level Plausibility",
     "Audits each individual prediction to check whether the top contributing features "
     "are clinically reasonable for that specific patient profile.",
     "Per-Patient"),
    ("03", "Clinical Implausibility Rate (CIR)",
     "A novel metric: the fraction of patients whose most influential feature is "
     "clinically implausible. Only 1.7% (1 of 60) — exceptionally trustworthy.",
     "Novel Metric"),
    ("04", "Subgroup Fairness Analysis",
     "Tests whether implausibility is concentrated in demographic subgroups (sex, age). "
     "No statistically significant differences were found (p = 0.317 / 0.514).",
     "Fairness"),
    ("05", "Explanation Stability",
     "Re-trains across 10 random seeds and measures explanation consistency. "
     "Mean pairwise Spearman ρ = 0.9179 — explanations are highly reproducible.",
     "Robustness"),
    ("06", "Method Comparison",
     "Compares SHAP, LIME, and Permutation importance against clinical ground truth. "
     "SHAP wins decisively (0.940 > 0.813 > 0.753).",
     "Benchmark"),
]

# 13 clinical features: (name, medical meaning, range/unit, clinical direction)
FEATURES = [
    ("Age", "Patient age in years; cardiovascular risk rises with age.", "29–77 yrs", "↑ risk"),
    ("Sex", "Biological sex; males carry higher baseline risk.", "M / F", "M ↑ risk"),
    ("Chest Pain Type", "Typical/atypical angina, non-anginal, asymptomatic.", "4 types", "Strong"),
    ("Resting BP", "Resting systolic blood pressure on admission.", "94–200 mmHg", "↑ risk"),
    ("Serum Cholesterol", "Serum cholesterol concentration.", "126–564 mg/dL", "↑ risk"),
    ("Fasting Blood Sugar", "Whether fasting glucose > 120 mg/dL.", "True / False", "Weak"),
    ("Resting ECG", "Resting electrocardiogram findings.", "3 categories", "Moderate"),
    ("Max Heart Rate", "Maximum heart rate achieved on exercise.", "71–202 bpm", "↓ risk"),
    ("Exercise Angina", "Angina induced by exercise.", "Yes / No", "Yes ↑ risk"),
    ("ST Depression", "Oldpeak: ST depression induced by exercise.", "0–6.2", "↑ risk"),
    ("ST Slope", "Slope of the peak exercise ST segment.", "3 types", "Strong"),
    ("Major Vessels", "Number of major vessels colored by fluoroscopy.", "0–3", "↑ risk"),
    ("Thalassemia", "Thalassemia blood disorder status.", "3 categories", "Strong"),
]

FAQS = [
    ("What makes CliniTrust different from other heart-disease predictors?",
     "Most models stop at accuracy. CliniTrust goes further by asking whether the model's "
     "*reasoning* aligns with established medical knowledge — turning a black box into an auditable, "
     "trustworthy clinical instrument."),
    ("What is the Clinical Implausibility Rate (CIR)?",
     "CIR is a novel metric introduced in this work: the percentage of patients for whom the model's "
     "single most influential feature is clinically implausible. CliniTrust achieves just 1.7%."),
    ("Why SHAP and not only LIME?",
     "We benchmarked all three. SHAP's feature ranking agreed with clinical literature at ρ = 0.940, "
     "beating LIME (0.813) and Permutation importance (0.753)."),
    ("Is the model fair across demographics?",
     "Subgroup analysis found no statistically significant differences in implausibility across sex "
     "(p = 0.317) or age groups (p = 0.514)."),
    ("Can I use this for real diagnosis?",
     "No. CliniTrust is a research demonstration platform. The interactive predictor here illustrates the "
     "interface and explanation workflow and must not be used for actual medical decisions."),
    ("Are the explanations stable?",
     "Yes. Across 10 random training seeds, the mean pairwise Spearman correlation of feature "
     "importances was 0.9179, indicating highly reproducible explanations."),
]

# ------------------------------------------------------------------------------
# 2. GLOBAL THEME (custom CSS — escapes the default Streamlit look)
# ------------------------------------------------------------------------------
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    :root{
      --navy:#0A1F44; --blue:#2563EB; --teal:#0EA5E9;
      --purple:#7C5CFC; --emerald:#10B981;
      --ink:#0B1220; --muted:#64748B;
      --glass:rgba(255,255,255,0.06);
      --border:rgba(255,255,255,0.10);
    }

    .stApp{
      background:
        radial-gradient(1200px 600px at 10% -10%, rgba(37,99,235,0.18), transparent 60%),
        radial-gradient(1000px 500px at 90% 0%, rgba(124,92,252,0.14), transparent 55%),
        linear-gradient(180deg,#070B16 0%, #0A1124 55%, #070B16 100%);
      color:#E6EDF7;
      font-family:'Inter',sans-serif;
    }
    #MainMenu, footer, header {visibility:hidden;}
    .block-container{padding-top:2rem; max-width:1180px;}

    /* sidebar */
    section[data-testid="stSidebar"]{
      background:linear-gradient(180deg,#0A1124,#070B16);
      border-right:1px solid var(--border);
    }
    section[data-testid="stSidebar"] *{color:#CBD5E1 !important;}

    /* typography */
    h1,h2,h3{font-family:'Inter',sans-serif; letter-spacing:-0.02em; color:#F4F8FF !important;}
    .hero-title{
      font-size:4.2rem; font-weight:900; line-height:1.02; letter-spacing:-0.04em;
      background:linear-gradient(120deg,#fff 0%, #B9D2FF 40%, #7C5CFC 100%);
      -webkit-background-clip:text; -webkit-text-fill-color:transparent;
      margin:0;
    }
    .hero-sub{font-size:1.25rem; color:#9FB3CE; font-weight:400; max-width:640px; line-height:1.6;}
    .eyebrow{
      display:inline-block; font-size:.78rem; font-weight:700; letter-spacing:.18em;
      text-transform:uppercase; color:#9FB3FF;
      padding:.45rem 1rem; border:1px solid var(--border); border-radius:999px;
      background:var(--glass); backdrop-filter:blur(10px);
    }

    /* glass cards */
    .glass{
      background:linear-gradient(160deg, rgba(255,255,255,0.07), rgba(255,255,255,0.02));
      border:1px solid var(--border); border-radius:22px;
      padding:1.6rem 1.7rem; backdrop-filter:blur(16px);
      box-shadow:0 20px 60px rgba(0,0,0,0.45);
      transition:transform .35s cubic-bezier(.22,1,.36,1), box-shadow .35s;
      height:100%;
    }
    .glass:hover{transform:translateY(-6px); box-shadow:0 30px 70px rgba(37,99,235,0.25);}

    .metric-val{font-size:2.6rem; font-weight:800;
      background:linear-gradient(120deg,#7CC4FF,#7C5CFC);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
    .metric-lab{font-size:.85rem; color:#9FB3CE; letter-spacing:.04em; text-transform:uppercase;}

    .badge{display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.08em;
      padding:.25rem .7rem; border-radius:999px; text-transform:uppercase;
      background:rgba(124,92,252,0.15); color:#C4B6FF; border:1px solid rgba(124,92,252,0.3);}

    .contrib-num{font-size:2.4rem; font-weight:900; color:rgba(124,92,252,0.5);}
    .feat-name{font-weight:700; color:#EaF1FF; font-size:1.02rem;}
    .feat-dir{font-size:.8rem; color:#7CC4FF; font-weight:600;}

    /* animated ECG */
    .ecg-wrap{width:100%; overflow:hidden; border-radius:18px;
      border:1px solid var(--border); background:rgba(8,14,28,0.6); padding:.4rem 0;}
    .ecg path{stroke:#0EA5E9; stroke-width:2.4; fill:none;
      filter:drop-shadow(0 0 6px rgba(14,165,233,0.9));
      stroke-dasharray:1400; stroke-dashoffset:1400;
      animation:draw 3.2s linear infinite;}
    @keyframes draw{to{stroke-dashoffset:0;}}

    .fade{animation:fadeUp .9s cubic-bezier(.22,1,.36,1) both;}
    @keyframes fadeUp{from{opacity:0; transform:translateY(22px);} to{opacity:1; transform:none;}}

    .stButton>button{
      background:linear-gradient(120deg,#2563EB,#7C5CFC); color:#fff;
      border:none; border-radius:14px; padding:.7rem 1.6rem; font-weight:700;
      box-shadow:0 10px 30px rgba(37,99,235,0.4); transition:transform .25s;}
    .stButton>button:hover{transform:translateY(-3px) scale(1.02);}

    .disclaimer{border-left:3px solid #F59E0B; background:rgba(245,158,11,0.08);
      padding:1rem 1.2rem; border-radius:12px; color:#FCD9A0; font-size:.9rem;}

    .pill{display:inline-block; padding:.3rem .8rem; margin:.2rem; border-radius:999px;
      background:var(--glass); border:1px solid var(--border); font-size:.82rem; color:#CBD5E1;}
    a{color:#7CC4FF !important;}
    hr{border-color:var(--border);}
    img{border-radius:16px;}

    /* sidebar toggle button */
    div[data-testid="stButton"] button#sidebar-toggle-btn{
      padding:.55rem 1.1rem; font-size:.85rem;
    }

    /* Disable Streamlit's own native sidebar collapse/expand arrow.
       That control is independent of our session_state toggle below and,
       once clicked, can leave the sidebar in a state our own button can't
       recover from. Our custom button is the only toggle from here on. */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    button[kind="header"]{
      display:none !important;
    }
    </style>
    """, unsafe_allow_html=True)


def inject_sidebar_visibility(sidebar_open: bool):
    """Show or hide the native Streamlit sidebar based on session state.
    Widgets inside st.sidebar keep running (so navigation state persists);
    only the visual presentation is toggled here. Always emits an explicit
    rule (for both open and closed) so each rerun reliably overwrites
    whatever the previous state left behind. Uses 'flex' (Streamlit's own
    default display for the sidebar) rather than 'block' so its internal
    layout isn't disturbed."""
    display_value = "flex" if sidebar_open else "none"
    st.markdown(
        f"<style>section[data-testid='stSidebar']{{display:{display_value} !important;}}</style>",
        unsafe_allow_html=True,
    )


ECG_SVG = """
<div class="ecg-wrap">
<svg viewBox="0 0 1200 120" preserveAspectRatio="none" width="100%" height="110">
  <path d="M0,60 L180,60 L210,60 L225,30 L240,90 L255,10 L270,110 L285,60 L320,60
           L460,60 L490,60 L505,30 L520,90 L535,10 L550,110 L565,60 L600,60
           L760,60 L790,60 L805,30 L820,90 L835,10 L850,110 L865,60 L900,60
           L1060,60 L1090,60 L1105,30 L1120,90 L1135,10 L1150,110 L1165,60 L1200,60"/>
</svg>
</div>
"""

# ------------------------------------------------------------------------------
# 3. SHARED UI HELPERS
# ------------------------------------------------------------------------------
def metric_card(value, label):
    st.markdown(f"""<div class="glass fade" style="text-align:center;">
        <div class="metric-val">{value}</div>
        <div class="metric-lab">{label}</div></div>""", unsafe_allow_html=True)

def eyebrow(text):
    st.markdown(f'<span class="eyebrow">{text}</span>', unsafe_allow_html=True)

def section_head(eb, title, sub=""):
    eyebrow(eb)
    st.markdown(f"<h2 style='font-size:2.6rem;font-weight:800;margin:.6rem 0 .4rem;'>{title}</h2>",
                unsafe_allow_html=True)
    if sub:
        st.markdown(f"<p style='color:#9FB3CE;font-size:1.1rem;max-width:760px;'>{sub}</p>",
                    unsafe_allow_html=True)

def figure_card(key, title, desc):
    st.markdown(f"<div class='glass fade'><div class='badge'>IEEE Figure</div>"
                f"<h3 style='margin:.7rem 0 .3rem;'>{title}</h3>"
                f"<p style='color:#9FB3CE;font-size:.95rem;'>{desc}</p></div>",
                unsafe_allow_html=True)
    st.image(FIGURES[key], use_container_width=True)

# ------------------------------------------------------------------------------
# 4. PREDICTION ENGINE (transparent clinical heuristic — demo only)
# ------------------------------------------------------------------------------
def predict(p):
    """Deterministic, explainable heuristic that mimics a trained classifier.
    Returns probability, risk band, and SHAP-like contributions."""
    contrib = {}
    contrib["Thalassemia"]      = {"Normal": -0.10, "Fixed Defect": 0.12, "Reversible Defect": 0.16}[p["thal"]]
    contrib["Chest Pain Type"]  = {"Typical Angina": 0.14, "Atypical Angina": 0.04,
                                   "Non-anginal": -0.04, "Asymptomatic": 0.16}[p["cp"]]
    contrib["Major Vessels"]    = 0.07 * p["ca"]
    contrib["ST Depression"]    = 0.06 * p["oldpeak"]
    contrib["ST Slope"]         = {"Upsloping": -0.05, "Flat": 0.07, "Downsloping": 0.10}[p["slope"]]
    contrib["Max Heart Rate"]   = (150 - p["thalach"]) * 0.0018
    contrib["Exercise Angina"]  = 0.10 if p["exang"] == "Yes" else -0.04
    contrib["Age"]              = (p["age"] - 54) * 0.004
    contrib["Serum Cholesterol"]= (p["chol"] - 240) * 0.0006
    contrib["Sex"]              = 0.06 if p["sex"] == "Male" else -0.04
    contrib["Resting BP"]       = (p["trestbps"] - 130) * 0.0010
    contrib["Resting ECG"]      = {"Normal": -0.02, "ST-T Abnormality": 0.05, "LV Hypertrophy": 0.04}[p["restecg"]]
    contrib["Fasting Blood Sugar"] = 0.02 if p["fbs"] == "True" else 0.0

    logit = 0.15 + sum(contrib.values())
    prob = 1 / (1 + np.exp(-6.0 * logit))
    prob = float(np.clip(prob, 0.02, 0.98))
    band = "High" if prob >= 0.66 else "Moderate" if prob >= 0.4 else "Low"
    return prob, band, contrib

# ------------------------------------------------------------------------------
# 5. PAGES
# ------------------------------------------------------------------------------
def page_home():
    eyebrow("Explainable Medical AI · Research Platform")
    st.markdown("<div class='fade'><h1 class='hero-title'>CliniTrust</h1></div>", unsafe_allow_html=True)
    st.markdown("<p class='hero-sub fade'>Building trust in medical AI through "
                "<b>explainable intelligence</b>. We don't just predict heart disease — "
                "we prove the model reasons like a clinician.</p>", unsafe_allow_html=True)
    st.markdown(ECG_SVG, unsafe_allow_html=True)
    st.write("")

    cols = st.columns(3)
    hero_stats = [("0.9453", "ROC-AUC"), ("0.9396", "Clinical Concordance ρ"), ("1.7%", "Implausibility Rate")]
    for c, (v, l) in zip(cols, hero_stats):
        with c: metric_card(v, l)

    st.write(""); st.write("")
    section_head("The Problem", "Most medical AI is a black box.",
                 "A model can be accurate yet reason for the wrong reasons. In medicine, an "
                 "unexplained prediction is an untrustworthy one. CliniTrust closes that gap.")

    st.write("")
    section_head("Research Contributions", "Six pillars of trustworthy AI.")
    grid = st.columns(3)
    for i, (num, title, desc, tag) in enumerate(CONTRIBUTIONS):
        with grid[i % 3]:
            st.markdown(f"""<div class='glass fade' style='margin-bottom:1rem;'>
                <div class='contrib-num'>{num}</div>
                <div class='badge'>{tag}</div>
                <h3 style='margin:.6rem 0 .4rem;font-size:1.15rem;'>{title}</h3>
                <p style='color:#9FB3CE;font-size:.9rem;'>{desc}</p></div>""",
                unsafe_allow_html=True)

    st.write("")
    section_head("The Workflow", "From data to trusted decision.")
    steps = ["Clinical Data", "ML Model", "SHAP Explanation",
             "Clinical Validation", "Trusted Prediction"]
    wc = st.columns(len(steps))
    for c, s, i in zip(wc, steps, range(len(steps))):
        with c:
            st.markdown(f"""<div class='glass fade' style='text-align:center;'>
              <div style='font-size:1.6rem;font-weight:900;color:#7C5CFC;'>{i+1}</div>
              <div style='font-weight:600;font-size:.92rem;margin-top:.3rem;'>{s}</div></div>""",
              unsafe_allow_html=True)

    st.write(""); st.write("")
    st.markdown("""<div class='glass fade' style='text-align:center;padding:2.4rem;'>
      <h2 style='font-size:2rem;'>Explore the live research demo</h2>
      <p style='color:#9FB3CE;'>Run an interactive prediction and watch the model explain itself.</p>
      </div>""", unsafe_allow_html=True)


def page_about():
    section_head("About", "Why medical AI needs explanations.",
                 "Understanding the science and the motivation behind CliniTrust.")
    blocks = [
        ("Heart Disease", "Cardiovascular disease is the world's leading cause of death. Early, "
         "reliable risk stratification saves lives — but only if clinicians can trust the tool."),
        ("Machine Learning", "Modern classifiers achieve high accuracy on tabular clinical data, "
         "learning subtle interactions across patient features."),
        ("The Black-Box Problem", "High accuracy alone is dangerous. A model may exploit spurious "
         "correlations, performing well on paper while reasoning incorrectly."),
        ("Explainable AI (SHAP)", "SHAP assigns each feature a contribution to every prediction, "
         "grounded in cooperative game theory — turning opacity into insight."),
        ("Clinical Plausibility", "Our key thesis: explanations must not only exist, they must "
         "agree with medical knowledge. Plausibility is the missing layer of trust."),
        ("Research Motivation", "CliniTrust operationalizes plausibility with measurable metrics — "
         "concordance, CIR, stability, and fairness — usable in any clinical AI audit."),
    ]
    g = st.columns(2)
    for i, (t, d) in enumerate(blocks):
        with g[i % 2]:
            st.markdown(f"""<div class='glass fade' style='margin-bottom:1rem;'>
              <h3 style='font-size:1.2rem;'>{t}</h3>
              <p style='color:#9FB3CE;'>{d}</p></div>""", unsafe_allow_html=True)

    st.write("")
    section_head("Objectives & Impact", "What this research delivers.")
    obj = ["Quantify whether AI explanations agree with clinical knowledge",
           "Introduce the Clinical Implausibility Rate (CIR) metric",
           "Benchmark SHAP vs LIME vs Permutation importance",
           "Audit subgroup fairness of explanations",
           "Demonstrate explanation stability across seeds",
           "Provide a reusable trust-evaluation framework for clinical AI"]
    for o in obj:
        st.markdown(f"<div class='pill'>✓ {o}</div>", unsafe_allow_html=True)


def page_research():
    section_head("Research", "Methodology & contributions.",
                 "The six research components that make CliniTrust a trust framework, not a predictor.")
    for num, title, desc, tag in CONTRIBUTIONS:
        st.markdown(f"""<div class='glass fade' style='margin-bottom:1rem;'>
          <div style='display:flex;align-items:center;gap:1rem;'>
            <div class='contrib-num'>{num}</div>
            <div><div class='badge'>{tag}</div>
            <h3 style='margin:.3rem 0;'>{title}</h3></div></div>
          <p style='color:#9FB3CE;'>{desc}</p></div>""", unsafe_allow_html=True)

    st.write("")
    section_head("Methodology Timeline", "How the study was conducted.")
    tl = [("Data", "UCI Heart Disease dataset, cleaned & preprocessed."),
          ("Model", "Gradient-boosted classifier, cross-validated (5-fold AUC 0.8962)."),
          ("Explain", "Global & per-patient SHAP attributions computed."),
          ("Validate", "Concordance, CIR, fairness, stability evaluated."),
          ("Benchmark", "SHAP compared against LIME & Permutation.")]
    for i, (t, d) in enumerate(tl):
        st.markdown(f"""<div class='glass fade' style='margin-bottom:.7rem;
          border-left:3px solid #7C5CFC;'>
          <b style='color:#C4B6FF;'>Step {i+1} · {t}</b>
          <p style='color:#9FB3CE;margin:.3rem 0 0;'>{d}</p></div>""", unsafe_allow_html=True)


def page_dataset():
    section_head("Dataset", "13 clinical features, fully transparent.",
                 "Every feature, its medical meaning, valid range, and clinical risk direction.")
    c = st.columns(3)
    for v, l in [("303", "Patient Records"), ("13", "Clinical Features"), ("2", "Outcome Classes")]:
        with c[[ "303","13","2"].index(v)]:
            metric_card(v, l)
    st.write("")
    df = pd.DataFrame(FEATURES, columns=["Feature", "Medical Meaning", "Range / Unit", "Clinical Direction"])
    st.dataframe(df, use_container_width=True, hide_index=True, height=520)

    st.write("")
    section_head("Preprocessing Pipeline", "From raw records to model-ready data.")
    steps = ["Load", "Clean Missing", "Encode Categoricals", "Scale Numerics", "Train/Test Split"]
    wc = st.columns(len(steps))
    for c, s, i in zip(wc, steps, range(len(steps))):
        with c:
            st.markdown(f"""<div class='glass fade' style='text-align:center;'>
              <div style='font-weight:900;color:#0EA5E9;'>{i+1}</div>
              <div style='font-size:.85rem;'>{s}</div></div>""", unsafe_allow_html=True)


def page_prediction():
    section_head("Prediction", "Interactive risk assessment.",
                 "Enter a patient profile and watch CliniTrust predict — and explain — its reasoning.")
    st.markdown("<div class='disclaimer'>⚠️ <b>Research demonstration only.</b> This interactive "
                "predictor illustrates the CliniTrust interface using a transparent heuristic engine. "
                "It is <b>not</b> a medical device and must not be used for diagnosis.</div>",
                unsafe_allow_html=True)
    st.write("")

    if "sample" not in st.session_state: st.session_state.sample = False
    cset = st.columns([1,1,1])
    if cset[0].button("📋 Load Sample Patient"): st.session_state.sample = True
    if cset[1].button("🔄 Reset"): st.session_state.sample = False

    s = st.session_state.sample
    with st.form("patient"):
        a, b, c = st.columns(3)
        age = a.slider("Age", 29, 77, 58 if s else 50)
        sex = b.selectbox("Sex", ["Male", "Female"], 0 if s else 0)
        cp  = c.selectbox("Chest Pain Type", ["Typical Angina","Atypical Angina","Non-anginal","Asymptomatic"],
                          3 if s else 1)
        trestbps = a.slider("Resting BP (mmHg)", 94, 200, 145 if s else 130)
        chol = b.slider("Cholesterol (mg/dL)", 126, 564, 290 if s else 240)
        fbs  = c.selectbox("Fasting Blood Sugar >120", ["False","True"], 0)
        restecg = a.selectbox("Resting ECG", ["Normal","ST-T Abnormality","LV Hypertrophy"], 1 if s else 0)
        thalach = b.slider("Max Heart Rate", 71, 202, 122 if s else 150)
        exang = c.selectbox("Exercise Angina", ["No","Yes"], 1 if s else 0)
        oldpeak = a.slider("ST Depression (Oldpeak)", 0.0, 6.2, 2.4 if s else 0.8, 0.1)
        slope = b.selectbox("ST Slope", ["Upsloping","Flat","Downsloping"], 2 if s else 0)
        ca = c.slider("Major Vessels (0–3)", 0, 3, 2 if s else 0)
        thal = a.selectbox("Thalassemia", ["Normal","Fixed Defect","Reversible Defect"], 2 if s else 0)
        submitted = st.form_submit_button("🫀 Predict")

    if submitted:
        p = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                 restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                 slope=slope, ca=ca, thal=thal)
        prob, band, contrib = predict(p)
        st.session_state.last_contrib = contrib
        color = {"High":"#EF4444","Moderate":"#F59E0B","Low":"#10B981"}[band]
        st.write("")
        r = st.columns(3)
        with r[0]: metric_card(f"{prob*100:.1f}%", "Disease Probability")
        with r[1]:
            st.markdown(f"""<div class='glass' style='text-align:center;'>
              <div class='metric-val' style='-webkit-text-fill-color:{color};color:{color};'>{band}</div>
              <div class='metric-lab'>Risk Level</div></div>""", unsafe_allow_html=True)
        with r[2]: metric_card(f"{max(prob,1-prob)*100:.0f}%", "Confidence")

        st.write("")
        rec = ("Urgent cardiology referral and further diagnostic workup recommended."
               if band=="High" else
               "Follow-up evaluation and lifestyle risk-factor management advised."
               if band=="Moderate" else
               "Low risk indicated; routine monitoring and healthy habits encouraged.")
        st.markdown(f"<div class='glass'><b>Recommendation</b><p style='color:#9FB3CE;'>{rec}</p></div>",
                    unsafe_allow_html=True)

        st.write("")
        st.markdown("<h3>Why this prediction? (SHAP-style contributions)</h3>", unsafe_allow_html=True)
        cdf = pd.DataFrame(sorted(contrib.items(), key=lambda x: -abs(x[1])),
                           columns=["Feature","Contribution"])
        st.bar_chart(cdf.set_index("Feature"), color="#7C5CFC")
        report = f"""CliniTrust Prediction Report
Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}
-----------------------------------------
Disease Probability : {prob*100:.1f}%
Risk Level          : {band}
Recommendation      : {rec}

Top Contributing Features:
""" + "\n".join(f"  {k}: {v:+.3f}" for k,v in sorted(contrib.items(), key=lambda x:-abs(x[1]))[:5])
        report += "\n\nDISCLAIMER: Research demonstration. Not for clinical use."
        st.download_button("⬇️ Download Report", report, "clinitrust_report.txt")


def page_explainability():
    section_head("Explainability", "How the model thinks.",
                 "Global SHAP attributions reveal which features drive predictions — and in which direction.")
    figure_card("shap_summary", "SHAP Summary Plot — Global Feature Importance",
                "Each dot is a patient. Position shows impact on the prediction; color shows the feature "
                "value (red = high, blue = low). Thalassemia, Chest Pain Type and Major Vessels dominate.")
    st.write("")
    cols = st.columns(2)
    pos = ["Thalassemia (reversible defect)", "Chest Pain Type (asymptomatic)",
           "Major Vessels (more vessels)", "ST Depression (higher oldpeak)", "Exercise Angina (present)"]
    neg = ["Max Heart Rate (higher = protective)", "Upsloping ST Slope",
           "Normal Thalassemia", "Lower Cholesterol", "Female Sex"]
    with cols[0]:
        st.markdown("<div class='glass'><h3 style='color:#EF8A8A;'>↑ Risk-Increasing</h3>" +
                    "".join(f"<div class='pill'>{x}</div>" for x in pos) + "</div>", unsafe_allow_html=True)
    with cols[1]:
        st.markdown("<div class='glass'><h3 style='color:#7FE3B0;'>↓ Risk-Decreasing</h3>" +
                    "".join(f"<div class='pill'>{x}</div>" for x in neg) + "</div>", unsafe_allow_html=True)
    st.write("")
    if "last_contrib" in st.session_state:
        st.markdown("<h3>Your last patient's explanation</h3>", unsafe_allow_html=True)
        cdf = pd.DataFrame(sorted(st.session_state.last_contrib.items(), key=lambda x:-abs(x[1])),
                           columns=["Feature","Contribution"])
        st.bar_chart(cdf.set_index("Feature"), color="#0EA5E9")
    else:
        st.info("Run a prediction on the Prediction page to see a patient-specific explanation here.")


def page_clinical_validation():
    section_head("Clinical Validation", "The novelty: does the AI reason like a clinician?",
                 "CliniTrust evaluates whether explanations agree with established clinical knowledge — "
                 "not just whether predictions are accurate.")
    c = st.columns(3)
    with c[0]: metric_card(METRICS["concordance"], "Global Concordance ρ")
    with c[1]: metric_card(METRICS["cir"], "Clinical Implausibility Rate")
    with c[2]: metric_card(METRICS["stability"], "Explanation Stability ρ")

    st.write("")
    figure_card("global_concord", "Global Clinical Concordance",
                "SHAP's global feature ranking vs a literature-derived clinical ranking. "
                "Spearman ρ = 0.940 (p < 0.0001) — near-perfect agreement with medical knowledge.")
    st.write("")
    figure_card("cir_breakdown", "Clinical Implausibility Rate (CIR) — 1.7%",
                "Only 1 of 60 patients had a clinically implausible top feature. The rare case traces "
                "to Thalassemia; 59 of 60 patients had zero implausible features in their top-3.")
    st.write("")
    figure_card("subgroup_fair", "Subgroup Fairness",
                "Implausibility across sex (p = 0.317, Fisher's exact) and age groups (p = 0.514, "
                "chi-square). No statistically significant disparities — explanations are fair.")
    st.write("")
    figure_card("stability", "Explanation Stability",
                "Across 10 random seeds, feature importances stay consistent (mean pairwise ρ = 0.918). "
                "ST Slope and Exercise Angina show the most rank instability.")
    st.write("")
    figure_card("method_compare", "Explainability Method Comparison",
                "SHAP, LIME and Permutation importance vs clinical ground truth. SHAP concords best "
                "(0.940), ahead of LIME (0.813) and Permutation (0.753).")

    st.write("")
    st.markdown("""<div class='glass fade'>
      <div class='badge'>Doctor's Perspective</div>
      <h3>Why this matters clinically</h3>
      <p style='color:#9FB3CE;'>A model that highlights Thalassemia, chest pain character, and vessel
      involvement is reasoning exactly as a cardiologist would. The 1.7% implausibility rate and strong
      concordance mean clinicians can trust not just <i>what</i> CliniTrust predicts, but <i>why</i>.</p>
      </div>""", unsafe_allow_html=True)


def page_dashboard():
    section_head("Dashboard", "Model performance analytics.",
                 "A consolidated view of predictive performance and explanation quality.")
    c = st.columns(3)
    kpis = [(METRICS["accuracy"],"Accuracy"), (METRICS["roc_auc"],"ROC-AUC"),
            (METRICS["cv_auc"],"5-Fold CV AUC")]
    for col,(v,l) in zip(c, kpis):
        with col: metric_card(v,l)
    st.write("")
    c2 = st.columns(3)
    for col,(v,l) in zip(c2, [("0.86","Precision"),("0.88","Recall"),("0.87","F1-Score")]):
        with col: metric_card(v,l)

    st.write("")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("<div class='glass'><h3>Confusion Matrix</h3></div>", unsafe_allow_html=True)
        cm = pd.DataFrame([[26,3],[1,15]],
            index=["Actual: No Disease","Actual: Disease"],
            columns=["Pred: No Disease","Pred: Disease"])
        st.dataframe(cm, use_container_width=True)
    with cols[1]:
        st.markdown("<div class='glass'><h3>Global SHAP Ranking (top features)</h3></div>",
                    unsafe_allow_html=True)
        rank = pd.DataFrame({
            "Feature":["Thalassemia","Chest Pain","Major Vessels","ST Depression","ST Slope","Max HR"],
            "Mean |SHAP|":[0.108,0.100,0.083,0.052,0.044,0.040]}).set_index("Feature")
        st.bar_chart(rank, color="#2563EB")

    st.write("")
    st.markdown("<div class='glass'><h3>Method Concordance with Clinical Ranking</h3></div>",
                unsafe_allow_html=True)
    mc = pd.DataFrame({"Method":["SHAP","LIME","Permutation"],
                       "Concordance ρ":[0.940,0.813,0.753]}).set_index("Method")
    st.bar_chart(mc, color="#7C5CFC")


def page_results():
    section_head("Results", "Consolidated research outputs.",
                 "Every headline finding from the CliniTrust study, in one place.")
    rows = [
        ("Accuracy", METRICS["accuracy"], "Test-set classification accuracy"),
        ("ROC-AUC", METRICS["roc_auc"], "Area under the ROC curve"),
        ("5-Fold CV AUC", METRICS["cv_auc"], "Cross-validated AUC"),
        ("Global Clinical Concordance", f"ρ = {METRICS['concordance']}", "SHAP vs clinical ranking"),
        ("Explanation Stability", f"ρ = {METRICS['stability']}", "Mean pairwise over 10 seeds"),
        ("Clinical Implausibility Rate", METRICS["cir"], "1 of 60 patients"),
        ("Method Comparison", "SHAP > LIME > Permutation", "0.940 > 0.813 > 0.753"),
        ("Subgroup Fairness", "No significant differences", "p = 0.317 / 0.514"),
    ]
    g = st.columns(2)
    for i,(t,v,d) in enumerate(rows):
        with g[i%2]:
            st.markdown(f"""<div class='glass fade' style='margin-bottom:1rem;'>
              <div class='metric-lab'>{t}</div>
              <div style='font-size:1.7rem;font-weight:800;color:#7CC4FF;'>{v}</div>
              <p style='color:#9FB3CE;font-size:.85rem;margin:.2rem 0 0;'>{d}</p></div>""",
              unsafe_allow_html=True)

    st.write("")
    st.markdown("""<div class='glass fade'><h3>Key Takeaway</h3>
      <p style='color:#9FB3CE;'>CliniTrust achieves strong predictive performance <b>and</b>,
      crucially, demonstrates that its explanations are clinically plausible, stable, and fair —
      establishing a reproducible standard for trustworthy medical AI.</p></div>""",
      unsafe_allow_html=True)


def page_faq():
    section_head("FAQ", "Questions, answered.")
    for q, a in FAQS:
        with st.expander(q):
            st.markdown(f"<p style='color:#9FB3CE;'>{a}</p>", unsafe_allow_html=True)


def page_contact():
    section_head("Contact", "The researcher behind CliniTrust.")
    st.markdown(f"""<div class='glass fade'>
      <div class='badge'>Author</div>
      <h2 style='margin:.5rem 0;'>Aditya Mohan</h2>
      <p style='color:#9FB3CE;font-size:1.05rem;'>B.Tech, Computer Science<br>
      KIET Group of Institutions</p>
      <p style='color:#9FB3CE;'>Researcher and developer of CliniTrust — an explainable AI
      framework for trustworthy heart disease prediction.</p>
      </div>""", unsafe_allow_html=True)
    st.write("")
    with st.form("contact"):
        a,b = st.columns(2)
        a.text_input("Name")
        b.text_input("Email")
        st.text_area("Message")
        if st.form_submit_button("Send Message"):
            st.success("Thank you — your message has been recorded (demo form).")


# ------------------------------------------------------------------------------
# 6. NAVIGATION / ROUTER
# ------------------------------------------------------------------------------
PAGES = {
    "🏠 Home": page_home,
    "ℹ️ About": page_about,
    "🔬 Research": page_research,
    "🗂️ Dataset": page_dataset,
    "🫀 Prediction": page_prediction,
    "💡 Explainability": page_explainability,
    "✅ Clinical Validation": page_clinical_validation,
    "📊 Dashboard": page_dashboard,
    "📈 Results": page_results,
    "❓ FAQ": page_faq,
    "✉️ Contact": page_contact,
}

def main():
    inject_css()

    # -------------------------------------------------------------
    # Sidebar show/hide toggle — one button, opens and closes it.
    # -------------------------------------------------------------
    if "sidebar_open" not in st.session_state:
        st.session_state.sidebar_open = True

    inject_sidebar_visibility(st.session_state.sidebar_open)

    toggle_label = "⟨⟨ Hide Menu" if st.session_state.sidebar_open else "☰ Show Menu"
    if st.button(toggle_label, key="sidebar_toggle_btn"):
        st.session_state.sidebar_open = not st.session_state.sidebar_open
        st.rerun()

    with st.sidebar:
        st.markdown("<h1 style='font-size:1.6rem;background:linear-gradient(120deg,#fff,#7C5CFC);"
                    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>🫀 CliniTrust</h1>",
                    unsafe_allow_html=True)
        st.markdown("<p style='font-size:.82rem;color:#7B8CA6;'>Explainable AI for Heart Disease</p>",
                    unsafe_allow_html=True)
        st.markdown("---")
        choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.markdown("<p style='font-size:.75rem;color:#5B6B85;'>Aditya Mohan · KIET<br>"
                    "Research Demonstration Platform</p>", unsafe_allow_html=True)

    PAGES[choice]()  

    st.write(""); st.markdown("---")
    st.markdown("<p style='text-align:center;color:#5B6B85;font-size:.82rem;'>"
                "CliniTrust — Building Trust in Medical AI through Explainable Intelligence · "
                "© 2026 Aditya Mohan · Research demonstration only, not for clinical use.</p>",
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
