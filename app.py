"""
Texas State Employee Compensation Estimator
Loads a frozen Random Forest pipeline (trained exactly per
Final_Texas_Salary_Prediction.ipynb) and estimates annual salary for a
Texas state government position from job title, agency, tenure, and
employment terms.
"""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Texas State Payroll Estimator",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

def _flatten_html(html: str) -> str:
    """Strip leading whitespace from every line before handing HTML to
    st.markdown. Streamlit's Markdown parser treats 4+ leading spaces as
    an indented code block, which can make nested, indented HTML render
    as literal visible text instead of being parsed as markup -- this
    guarantees that never happens regardless of how the f-string is
    indented in the source for readability."""
    return "\n".join(line.strip() for line in html.strip("\n").split("\n"))


@st.cache_resource
def load_bundle():
    return joblib.load("texas_salary_pipeline.joblib")

B = load_bundle()
MODEL = B["model"]
FEATURE_COLUMNS = B["feature_columns"]
CLASS_TITLE_LOOKUP = B["class_title_lookup"]
AGENCY_LOOKUP = B["agency_lookup"]
ETHNICITY_OPTIONS = B["ethnicity_options"]
GENDER_OPTIONS = B["gender_options"]
CLASSIFICATION_OPTIONS = B["classification_options"]
REGULARITY_OPTIONS = B["regularity_options"]
EMPLOYMENT_TYPE_OPTIONS = B["employment_type_options"]
NUMERIC_STATS = B["numeric_stats"]
IMPORTANCES = B["feature_importances"]
DEMO_VALUES = B["demo_values"]
DEMO_META = B["demo_meta"]
METRICS = B["metrics"]
N_ROWS = B["n_rows"]
N_AGENCIES = B["n_agencies"]
N_TITLES = B["n_titles"]

TITLE_OPTIONS = sorted(CLASS_TITLE_LOOKUP.keys())
AGENCY_OPTIONS = sorted(AGENCY_LOOKUP.keys())

DISPLAY_IMPORTANCE_LABELS = {
    "CLASS TITLE": "Job Title", "AGENCY": "Agency", "EXPERIENCE": "Experience",
    "HRS PER WK": "Hours / Week", "HRLY RATE": "Hourly Rate", "Full_Time": "Full-Time Status",
    "Classified": "Classification", "Regular": "Regularity",
}

# --------------------------------------------------------------------------
# Styling -- civic / state-government dossier theme: deep navy + Texas
# maroon accent + parchment report + gold star seal
# --------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
  --navy-dark: #0b1522;
  --navy: #101f33;
  --maroon: #7a2530;
  --maroon-light: #a8394a;
  --gold: #c9a24b;
  --gold-light: #e0bf74;
  --parchment: #f5f1e6;
  --ink: #1d2420;
  --chalk: #eae6da;
  --line: rgba(234, 230, 218, 0.14);
}

#MainMenu, footer, header {visibility: hidden;}
.stApp {
  background:
    radial-gradient(1100px 550px at 85% -10%, rgba(122,37,48,0.16), transparent),
    linear-gradient(180deg, var(--navy-dark) 0%, var(--navy) 55%, var(--navy-dark) 100%);
  color: var(--chalk);
  font-family: 'Inter', sans-serif;
}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px;}
h1, h2, h3 { font-family: 'Source Serif 4', serif; color: var(--chalk); letter-spacing: -0.01em; }

.dossier-eyebrow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem; letter-spacing: 0.26em; text-transform: uppercase;
  color: var(--gold-light);
  border: 1px solid rgba(201,162,75,0.35);
  display: inline-block; padding: 4px 12px; border-radius: 2px; margin-bottom: 14px;
}
.dossier-title { font-size: 2.6rem; font-weight: 600; line-height: 1.08; margin: 0 0 10px 0; }
.dossier-sub {
  color: rgba(234,230,218,0.72); font-size: 1.0rem; max-width: 680px; line-height: 1.55;
}
.dossier-meta {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; color: rgba(201,162,75,0.8);
  margin-top: 14px; border-top: 1px solid var(--line); padding-top: 12px;
  display: flex; gap: 26px; flex-wrap: wrap;
}

.section-label {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--gold-light);
  margin: 6px 0 10px 2px; border-left: 2px solid var(--maroon-light); padding-left: 10px;
}

.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; letter-spacing: 0.04em;
  text-transform: uppercase; color: rgba(234,230,218,0.55); padding: 10px 14px; background: transparent;
}
.stTabs [aria-selected="true"] { color: var(--gold-light) !important; border-bottom: 2px solid var(--maroon-light) !important; }

.stSlider label, .stSelectbox label, .stNumberInput label {
  font-family: 'Inter', sans-serif !important; font-size: 0.86rem !important;
  color: rgba(234,230,218,0.85) !important; font-weight: 500;
}
.stSlider [data-baseweb="slider"] > div > div {background: var(--maroon-light) !important;}
div[data-testid="stThumbValue"] {color: var(--gold-light) !important; font-family: 'IBM Plex Mono', monospace;}

.stButton > button {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; letter-spacing: 0.07em;
  text-transform: uppercase; border-radius: 3px; padding: 0.6rem 1.1rem;
  border: 1px solid var(--gold); transition: all 0.15s ease;
}
.stButton > button[kind="primary"] { background: var(--maroon); color: var(--chalk); font-weight: 700; border-color: var(--maroon-light); }
.stButton > button[kind="primary"]:hover { background: var(--maroon-light); }
.stButton > button[kind="secondary"] { background: transparent; color: var(--gold-light); }
.stButton > button[kind="secondary"]:hover { background: rgba(201,162,75,0.1); }

.report-card {
  background: var(--parchment); color: var(--ink); border-radius: 4px;
  padding: 30px 30px 24px 30px; box-shadow: 0 18px 40px rgba(0,0,0,0.35);
  position: relative; overflow: hidden;
}
.report-card::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 5px;
  background: linear-gradient(90deg, var(--maroon), var(--gold), var(--maroon));
}
.report-eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.2em; text-transform: uppercase; color: rgba(29,36,32,0.55); }
.seal-row { display: flex; align-items: center; gap: 16px; margin: 14px 0 6px 0; }
.seal {
  width: 62px; height: 62px; min-width: 62px; border-radius: 50%;
  border: 2px solid var(--gold);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.6rem; color: var(--maroon);
  background: radial-gradient(circle, rgba(201,162,75,0.15), transparent 70%);
}
.estimate-amount { font-family: 'Source Serif 4', serif; font-weight: 700; font-size: 2.05rem; color: var(--maroon); line-height: 1.1; }
.estimate-sub { font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; color: rgba(29,36,32,0.55); margin-top: 2px; }
.range-note {
  font-size: 0.88rem; line-height: 1.55; color: rgba(29,36,32,0.85);
  margin: 12px 0 16px 0; padding-top: 14px; border-top: 1px dashed rgba(29,36,32,0.2);
}
.confidence-band {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; color: var(--ink);
  background: rgba(122,37,48,0.06); border: 1px solid rgba(122,37,48,0.18);
  border-radius: 3px; padding: 10px 14px; margin-top: 4px;
}
.placeholder-card {
  background: rgba(245,241,230,0.05); border: 1px dashed rgba(201,162,75,0.4); border-radius: 4px;
  padding: 60px 30px; text-align: center; color: rgba(234,230,218,0.55); font-size: 0.92rem; line-height: 1.6;
}
.dossier-footer {
  margin-top: 48px; padding-top: 18px; border-top: 1px solid var(--line);
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; color: rgba(234,230,218,0.45); line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Session state -- form seeds with a real record from the dataset so the
# report can be generated with zero edits, as an instant demo.
# --------------------------------------------------------------------------
def seed_defaults():
    st.session_state["title_select"] = DEMO_META["job_title"]
    st.session_state["agency_select"] = DEMO_META["agency"]
    st.session_state["hrly_rate"] = float(DEMO_VALUES["HRLY RATE"])
    st.session_state["hrs_per_wk"] = float(DEMO_VALUES["HRS PER WK"])
    st.session_state["experience"] = max(0, int(round(DEMO_VALUES["EXPERIENCE"])))
    st.session_state["classification_select"] = (
        "CLASSIFIED" if DEMO_VALUES["Classified"] == 1 else "UNCLASSIFIED")
    st.session_state["regularity_select"] = "REGULAR" if DEMO_VALUES["Regular"] == 1 else "TEMPORARY"
    st.session_state["employment_type_select"] = "FULL-TIME" if DEMO_VALUES["Full_Time"] == 1 else "PART-TIME"
    eth = next((e for e in ETHNICITY_OPTIONS if DEMO_VALUES.get(f"ETHNICITY_{e}", 0) == 1), "AM INDIAN")
    st.session_state["ethnicity_select"] = eth
    st.session_state["gender_select"] = "MALE" if DEMO_VALUES.get("GENDER_MALE", 0) == 1 else "FEMALE"

if "seeded" not in st.session_state:
    seed_defaults()
    st.session_state["seeded"] = True
if "result" not in st.session_state:
    st.session_state["result"] = None

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="dossier-eyebrow">Public Payroll Analytics &middot; Predictive Model</div>
<div class="dossier-title">Texas State Payroll Estimator</div>
<div class="dossier-sub">
Estimate annual compensation for a Texas state government position from job title,
agency, tenure and employment terms &mdash; trained on {N_ROWS:,} public employee payroll
records across {N_AGENCIES} state agencies and {N_TITLES:,} job titles. Demographic fields
are included only because the source analysis also examines pay-equity patterns across
agencies; they are minor contributors to the estimate (see feature importance below).
</div>
<div class="dossier-meta">
  <span>MODEL&nbsp; Random Forest Regressor (tuned)</span>
  <span>TEST MAE&nbsp; ${METRICS['mae']:,.0f}</span>
  <span>TEST R&sup2;&nbsp; {METRICS['r2']:.3f}</span>
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")

left, right = st.columns([1.15, 1], gap="large")

# --------------------------------------------------------------------------
# LEFT -- input form
# --------------------------------------------------------------------------
with left:
    st.markdown('<div class="section-label">Position Record</div>', unsafe_allow_html=True)

    bcol1, bcol2 = st.columns(2)
    with bcol1:
        if st.button(f"\u21bb  Load demo record", use_container_width=True,
                     type="secondary", key="demo_btn"):
            seed_defaults()
            st.session_state["result"] = None
    with bcol2:
        predict_clicked = st.button("\u25b6  Generate Compensation Estimate", use_container_width=True,
                                     type="primary", key="predict_btn")

    tab1, tab2, tab3, tab4 = st.tabs(["Position & Agency", "Compensation Basis",
                                       "Tenure & Status", "Demographics"])

    with tab1:
        st.selectbox("Job Title", TITLE_OPTIONS, key="title_select")
        st.selectbox("Agency", AGENCY_OPTIONS, key="agency_select")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.slider("Hourly Rate ($, 0 if salaried)", 0.0, 120.0, step=0.5, key="hrly_rate")
        with c2:
            st.slider("Hours per Week", 1, 70, key="hrs_per_wk")

    with tab3:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.slider("Years of Experience", 0, 45, key="experience")
        with c2:
            st.selectbox("Classification", CLASSIFICATION_OPTIONS, key="classification_select")
        with c3:
            st.selectbox("Regularity", REGULARITY_OPTIONS, key="regularity_select")
        st.selectbox("Employment Type", EMPLOYMENT_TYPE_OPTIONS, key="employment_type_select")

    with tab4:
        st.caption("Included for pay-equity transparency, consistent with the source "
                    "analysis's wage-disparity study \u2014 not primary drivers of the estimate.")
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Ethnicity", ETHNICITY_OPTIONS, key="ethnicity_select")
        with c2:
            st.selectbox("Gender", GENDER_OPTIONS, key="gender_select")

# --------------------------------------------------------------------------
# Build feature row + predict
# --------------------------------------------------------------------------
def current_row_dict():
    d = {}
    d["AGENCY"] = float(AGENCY_LOOKUP[st.session_state["agency_select"]])
    d["CLASS TITLE"] = float(CLASS_TITLE_LOOKUP[st.session_state["title_select"]])
    d["HRLY RATE"] = float(st.session_state["hrly_rate"])
    d["HRS PER WK"] = float(st.session_state["hrs_per_wk"])
    d["EXPERIENCE"] = float(st.session_state["experience"])
    d["Classified"] = 1.0 if st.session_state["classification_select"] == "CLASSIFIED" else 0.0
    d["Regular"] = 1.0 if st.session_state["regularity_select"] == "REGULAR" else 0.0
    d["Full_Time"] = 1.0 if st.session_state["employment_type_select"] == "FULL-TIME" else 0.0
    for e in ETHNICITY_OPTIONS:
        col = f"ETHNICITY_{e}"
        if col in FEATURE_COLUMNS:
            d[col] = 1.0 if st.session_state["ethnicity_select"] == e else 0.0
    d["GENDER_MALE"] = 1.0 if st.session_state["gender_select"] == "MALE" else 0.0
    return d

if predict_clicked:
    row = current_row_dict()
    X_row = pd.DataFrame([row])[FEATURE_COLUMNS]
    pred = float(MODEL.predict(X_row)[0])
    tree_preds = np.array([t.predict(X_row.values)[0] for t in MODEL.estimators_])
    lo, hi = float(np.percentile(tree_preds, 10)), float(np.percentile(tree_preds, 90))
    st.session_state["result"] = {"pred": pred, "lo": lo, "hi": hi, "row": row}

# --------------------------------------------------------------------------
# RIGHT -- report card + feature importance
# --------------------------------------------------------------------------
with right:
    st.markdown('<div class="section-label">Compensation Estimate</div>', unsafe_allow_html=True)

    if st.session_state["result"] is None:
        st.markdown(_flatten_html("""
        <div class="placeholder-card">
          No estimate generated yet.<br><br>
          Review the position record on the left (pre-filled with a real record),
          then click <strong>Generate Compensation Estimate</strong>.
        </div>
        """), unsafe_allow_html=True)
    else:
        r = st.session_state["result"]
        pred, lo, hi = r["pred"], r["lo"], r["hi"]

        st.markdown(_flatten_html(f"""
        <div class="report-card">
          <div class="report-eyebrow">Estimated Annual Compensation</div>
          <div class="seal-row">
            <div class="seal">&#9733;</div>
            <div>
              <div class="estimate-amount">${pred:,.0f}</div>
              <div class="estimate-sub">Model: Tuned Random Forest &middot; Test MAE ${METRICS['mae']:,.0f}</div>
            </div>
          </div>
          <div class="confidence-band">10th&ndash;90th percentile across trees: ${lo:,.0f} &ndash; ${hi:,.0f}</div>
          <div class="range-note">
            This is a statistical estimate from historical payroll patterns, not an
            official salary determination. It reflects the position, agency, tenure and
            employment terms entered &mdash; job title and agency together account for
            over 75% of the model's decision weight (see below).
          </div>
        </div>
        """), unsafe_allow_html=True)

        st.write("")

        top_imp = sorted(IMPORTANCES.items(), key=lambda x: -x[1])[:6]
        labels = [DISPLAY_IMPORTANCE_LABELS.get(k, k.replace("ETHNICITY_", "Ethnicity: ").replace("GENDER_", "Gender: ").title())
                  for k, _ in top_imp]
        values = [v * 100 for _, v in top_imp]

        fig = go.Figure(go.Bar(
            x=values[::-1], y=labels[::-1], orientation="h",
            marker=dict(color="#c9a24b", line=dict(color="#7a2530", width=1)),
            text=[f"{v:.1f}%" for v in values[::-1]], textposition="outside",
            textfont=dict(color="rgba(234,230,218,0.85)", family="IBM Plex Mono"),
        ))
        fig.update_layout(
            title=dict(text="What Drives This Estimate", font=dict(size=13, color="rgba(234,230,218,0.75)",
                                                                     family="Inter"), x=0),
            xaxis=dict(title="Relative importance (%)", showgrid=False,
                       tickfont=dict(size=10, color="rgba(234,230,218,0.5)"),
                       title_font=dict(size=10, color="rgba(234,230,218,0.5)")),
            yaxis=dict(tickfont=dict(size=11, color="rgba(234,230,218,0.85)", family="Inter")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=40, t=40, b=30), height=320,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="dossier-footer">
METHODOLOGY &mdash; 14 features (job title, agency, hourly rate, weekly hours, tenure,
classification/regularity/full-time flags, ethnicity, gender) after dropping identifiers,
near-empty administrative columns, and two leakage features (MONTHLY, summed_annual_salary).
Four models were compared (Linear Regression, Decision Tree, Random Forest,
HistGradientBoosting); Random Forest was tuned via RandomizedSearchCV and selected for
production on MAE/RMSE/R&sup2;. Salary outliers were capped (not removed) via the IQR rule
prior to training, since EDA confirmed high earners are genuine senior/specialist roles,
not data errors. Full analysis in the accompanying notebook.
</div>
""", unsafe_allow_html=True)
