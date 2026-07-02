"""
Heart Disease Prediction — Full Streamlit GUI
Run with:  streamlit run app.py
"""
import warnings
warnings.filterwarnings("ignore")

import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

RANDOM_STATE = 42
TARGET_COL   = "Heart_Disease"
DROP_COLS    = ["Column1", "Name"]

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────
#  COLOR PALETTE  — extracted from Power BI dashboard
# ──────────────────────────────────────────────────────────────────────
C = {
    "bg":           "#0D1117",   # darkest background
    "surface":      "#161D27",   # card / sidebar background
    "surface2":     "#1C2535",   # inner card bg
    "border":       "#243044",   # subtle border
    "text":         "#E8EDF2",   # primary text
    "muted":        "#8B99AE",   # secondary text

    # metric accent colours (matching dashboard KPI cards)
    "cyan":         "#00D4FF",   # Total Patients (cyan)
    "red":          "#E8545A",   # Heart Disease Rate (coral red)
    "orange":       "#FF9F43",   # High Risk Patients
    "purple":       "#B06AB3",   # Follow-Up 30D
    "green":        "#00C48C",   # Follow-Up 14D / Normal cases

    # chart bar colours (matches dashboard bar chart)
    "bar1":         "#E8545A",   # Infectious  — red
    "bar2":         "#00C48C",   # Healthy     — green
    "bar3":         "#E8923A",   # Metabolic   — orange
    "bar4":         "#00BFD8",   # Cardio      — teal
    "bar5":         "#9B6BD4",   # Bacterial   — purple
    "bar6":         "#F5A623",
    "bar7":         "#7C8CF8",
    "bar8":         "#FF6B81",
    "bar9":         "#5EEAD4",
}

CHART_PAL = [C["bar1"], C["bar2"], C["bar3"], C["bar4"], C["bar5"],
             C["bar6"], C["bar7"], C["bar8"], C["bar9"]]

plt.rcParams.update({
    "figure.facecolor":  C["surface"],
    "axes.facecolor":    C["surface"],
    "savefig.facecolor": C["surface"],
    "axes.edgecolor":    C["border"],
    "axes.labelcolor":   C["text"],
    "text.color":        C["text"],
    "xtick.color":       C["muted"],
    "ytick.color":       C["muted"],
    "axes.titlecolor":   C["text"],
    "grid.color":        C["border"],
    "font.size":         10,
})
sns.set_palette(CHART_PAL)

# ──────────────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── Global background ── */
.stApp {{
    background-color: {C['bg']};
    color: {C['text']};
}}
/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: {C['surface']};
    border-right: 1px solid {C['border']};
}}
section[data-testid="stSidebar"] * {{ color: {C['text']} !important; }}

/* ── Typography ── */
h1, h2, h3 {{ color: {C['text']} !important; font-weight: 700 !important; letter-spacing: 0.3px; }}

/* ── Page header banner ── */
.dash-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    background: {C['surface']};
    border: 1px solid {C['border']};
    border-top: 3px solid {C['cyan']};
    border-radius: 0 0 14px 14px;
    padding: 16px 22px;
    margin-bottom: 20px;
}}
.dash-header .title {{ font-size: 1.5rem; font-weight: 800; color: {C['text']}; margin: 0; letter-spacing: 0.5px; }}
.dash-header .sub   {{ font-size: 0.78rem; color: {C['muted']}; margin: 2px 0 0; letter-spacing: 1.2px; text-transform: uppercase; }}

/* ── KPI metric cards ── */
div[data-testid="stMetric"] {{
    background: {C['surface']};
    border: 1px solid {C['border']};
    border-radius: 10px;
    padding: 16px 18px;
}}
div[data-testid="stMetricLabel"] {{ color: {C['muted']} !important; font-size: 0.8rem !important; }}

/* ── Buttons ── */
.stButton > button, .stFormSubmitButton > button {{
    background: {C['red']};
    color: #fff;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 0.5em 1.6em;
    transition: all 0.18s ease;
    box-shadow: 0 2px 10px rgba(232,84,90,0.4);
    letter-spacing: 0.4px;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
    background: #FF6B6B;
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(232,84,90,0.55);
}}

/* ── DataFrames ── */
div[data-testid="stDataFrame"] {{
    border: 1px solid {C['border']};
    border-radius: 10px;
    overflow: hidden;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab"] {{ color: {C['muted']}; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: {C['cyan']} !important; border-bottom-color: {C['cyan']} !important; }}

/* ── Select / inputs ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"]  > div {{
    background: {C['surface2']} !important;
    border-color: {C['border']} !important;
    color: {C['text']} !important;
}}

/* ── Sidebar radio nav ── */
div[role="radiogroup"] label {{
    background: {C['surface2']};
    border: 1px solid {C['border']};
    border-radius: 8px;
    padding: 9px 13px;
    margin-bottom: 6px;
    cursor: pointer;
    transition: border-color 0.15s;
}}
div[role="radiogroup"] label:hover {{ border-color: {C['cyan']}; }}

/* ── Alerts ── */
div[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid {C['border']}; }}

/* ── Section divider ── */
hr {{ border-color: {C['border']}; }}

/* ── Metric value colour overrides via sibling spans ── */
.cyan-val  div[data-testid="stMetricValue"] {{ color: {C['cyan']}   !important; }}
.red-val   div[data-testid="stMetricValue"] {{ color: {C['red']}    !important; }}
.orange-val div[data-testid="stMetricValue"]{{ color: {C['orange']} !important; }}
.purple-val div[data-testid="stMetricValue"]{{ color: {C['purple']} !important; }}
.green-val div[data-testid="stMetricValue"] {{ color: {C['green']}  !important; }}

/* ── Result card ── */
.result-positive {{
    background: rgba(232,84,90,0.15);
    border: 1px solid {C['red']};
    border-left: 4px solid {C['red']};
    border-radius: 10px;
    padding: 18px 22px;
    font-size: 1.1rem;
    font-weight: 700;
    color: {C['red']};
}}
.result-negative {{
    background: rgba(0,196,140,0.12);
    border: 1px solid {C['green']};
    border-left: 4px solid {C['green']};
    border-radius: 10px;
    padding: 18px 22px;
    font-size: 1.1rem;
    font-weight: 700;
    color: {C['green']};
}}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────
#  DATA LOADING & FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_raw(file=None) -> pd.DataFrame:
    if file is None:
        return pd.read_excel("heart_disease_data.xlsx")
    return pd.read_excel(file)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Blood_Pressure" in df.columns:
        bp = df["Blood_Pressure"].astype(str).str.split("/", n=1, expand=True)
        df["Systolic_BP"]  = pd.to_numeric(bp[0], errors="coerce")
        df["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
        df["Pulse_Pressure"] = df["Systolic_BP"] - df["Diastolic_BP"]
        df.drop(columns=["Blood_Pressure"], inplace=True)
    if "Last_Visit_Date" in df.columns:
        d = pd.to_datetime(df["Last_Visit_Date"], errors="coerce")
        df["Days_Since_Visit"] = (pd.Timestamp.today() - d).dt.days
        df.drop(columns=["Last_Visit_Date"], inplace=True)
    if "Follow_Up" in df.columns:
        df["Follow_Up_Days"] = df["Follow_Up"].astype(str).str.extract(r"(\d+)").astype(float)
        df.drop(columns=["Follow_Up"], inplace=True)
    drop = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=drop, inplace=True)
    return df


def get_feature_lists(df):
    feat = df.drop(columns=[TARGET_COL]) if TARGET_COL in df.columns else df
    return (feat.select_dtypes(include=[np.number]).columns.tolist(),
            feat.select_dtypes(exclude=[np.number]).columns.tolist())


def build_preprocessor(num_f, cat_f):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc",  StandardScaler())]), num_f),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_f),
    ])


def get_models():
    m = {
        "Logistic Regression":   LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "K-Nearest Neighbors":   KNeighborsClassifier(),
        "Naive Bayes":           GaussianNB(),
        "Decision Tree":         DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest":         RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                        random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting":     GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)":             SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        "Neural Network (MLP)":  MLPClassifier(max_iter=500, random_state=RANDOM_STATE),
    }
    if XGB_AVAILABLE:
        m["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE)
    return m


@st.cache_resource(show_spinner=False)
def train_all_models(df: pd.DataFrame):
    df  = df.dropna(subset=[TARGET_COL])
    X   = df.drop(columns=[TARGET_COL])
    y   = df[TARGET_COL].astype(int)
    num_f, cat_f = get_feature_lists(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    preprocessor = build_preprocessor(num_f, cat_f)
    results, fitted, roc_data = [], {}, {}

    for name, model in get_models().items():
        pipe = Pipeline([("pre", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr)
        results.append({
            "Model":     name,
            "Accuracy":  accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall":    recall_score(y_test, y_pred, zero_division=0),
            "F1":        f1_score(y_test, y_pred, zero_division=0),
            "ROC_AUC":   roc_auc_score(y_test, y_proba),
        })
        fitted[name] = pipe

    comparison = (pd.DataFrame(results)
                  .sort_values("ROC_AUC", ascending=False)
                  .reset_index(drop=True))
    best_name = comparison.iloc[0]["Model"]
    return comparison, fitted, best_name, (X_test, y_test), roc_data, num_f, cat_f


# ──────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style="text-align:center;padding:14px 0 10px;">
  <div style="font-size:2rem;">🫀</div>
  <div style="font-size:1rem;font-weight:800;color:{C['text']};letter-spacing:0.5px;">Heart Disease</div>
  <div style="font-size:0.72rem;color:{C['muted']};letter-spacing:1px;text-transform:uppercase;">Prediction System</div>
</div>
<hr style="border-color:{C['border']};margin:8px 0 14px;"/>
""", unsafe_allow_html=True)

uploaded = st.sidebar.file_uploader("Upload a different dataset (optional)", type=["xlsx", "xls", "csv"])
raw_df  = load_raw() if uploaded is None else (
    pd.read_excel(uploaded) if uploaded.name.endswith(("xlsx", "xls")) else pd.read_csv(uploaded))
eng_df  = engineer_features(raw_df)

st.sidebar.markdown(f"""
<div style="background:{C['surface2']};border:1px solid {C['border']};border-radius:8px;padding:12px 14px;margin:14px 0;">
  <div style="color:{C['muted']};font-size:0.75rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Dataset Info</div>
  <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
    <span style="color:{C['muted']};font-size:0.82rem;">Total Rows</span>
    <span style="color:{C['cyan']};font-weight:700;">{raw_df.shape[0]:,}</span>
  </div>
  <div style="display:flex;justify-content:space-between;">
    <span style="color:{C['muted']};font-size:0.82rem;">Columns</span>
    <span style="color:{C['cyan']};font-weight:700;">{raw_df.shape[1]}</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not XGB_AVAILABLE:
    st.sidebar.warning("xgboost not installed — excluded from model list.")

page = st.sidebar.radio(
    "Navigation",
    ["📊  Overview & EDA", "🤖  Train & Compare Models", "🔮  Predict New Patient"],
)

# ──────────────────────────────────────────────────────────────────────
#  PAGE HEADER
# ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="dash-header">
  <div style="font-size:2.2rem;line-height:1;">🫀</div>
  <div>
    <div class="title">HEART DISEASE PREDICTION — ML MODULE</div>
    <div class="sub">Population Health Analytics &nbsp;·&nbsp; Clinical Decision Support &nbsp;·&nbsp; Graduation Project</div>
  </div>
</div>
""", unsafe_allow_html=True)


# helper — coloured metric card via wrapper div
def kpi(col, label, value, colour):
    col.markdown(f"""
<div style="background:{C['surface']};border:1px solid {C['border']};border-top:3px solid {colour};
            border-radius:10px;padding:16px 18px;text-align:center;">
  <div style="font-size:1.9rem;font-weight:800;color:{colour};line-height:1.1;">{value}</div>
  <div style="font-size:0.78rem;color:{C['muted']};margin-top:5px;letter-spacing:0.5px;">{label}</div>
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW & EDA
# ══════════════════════════════════════════════════════════════════════
if page == "📊  Overview & EDA":
    st.header("Data Overview")

    pos  = int(raw_df[TARGET_COL].sum())
    neg  = len(raw_df) - pos
    rate = raw_df[TARGET_COL].mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Total Patients",       f"{len(raw_df):,}",  C["cyan"])
    kpi(c2, "Heart Disease Rate %", f"{rate:.2f}%",       C["red"])
    kpi(c3, "Heart Disease Cases",  f"{pos:,}",           C["red"])
    kpi(c4, "Normal Cases",         f"{neg:,}",           C["green"])
    kpi(c5, "Total Features",       f"{raw_df.shape[1]-1}", C["purple"])

    st.markdown("<br/>", unsafe_allow_html=True)
    st.subheader("Raw Data Preview")
    st.dataframe(raw_df.head(20), use_container_width=True)

    st.markdown("---")

    # ── Row: distribution + correlation ──
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Disease Distribution")
        fig, ax = plt.subplots(figsize=(3.8, 3.8))
        vals   = [neg, pos]
        labels = ["Normal Cases", "Heart Disease Cases"]
        colors = [C["green"], C["red"]]
        wedges, texts, autotexts = ax.pie(
            vals, labels=None, colors=colors, autopct="%1.1f%%",
            startangle=90, pctdistance=0.75,
            wedgeprops=dict(width=0.52, edgecolor=C["surface"], linewidth=2),
        )
        for at in autotexts:
            at.set_color(C["text"]); at.set_fontweight("bold"); at.set_fontsize(10)
        ax.legend(labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
                  ncol=1, facecolor=C["surface"], edgecolor=C["border"],
                  labelcolor=C["text"], fontsize=9,
                  handles=[plt.Line2D([0],[0], marker="o", color="w",
                            markerfacecolor=c, markersize=9) for c in colors])
        ax.set_title("Disease Distribution", color=C["text"], fontsize=12, fontweight="bold", pad=10)
        fig.tight_layout()
        st.pyplot(fig)

    with col_right:
        st.subheader("Heart Disease Rate by Diagnosis Category")
        if "Diagnosis_Code" in raw_df.columns:
            cat_map = {
                "I": "Cardiovascular", "A": "Infectious", "B": "Bacterial Infection",
                "E": "Metabolic",      "Z": "Healthy/Not Recorded",
            }
            tmp = raw_df.copy()
            tmp["Category"] = tmp["Diagnosis_Code"].astype(str).str[0].map(cat_map).fillna("Other")
            rates_cat = tmp.groupby("Category")[TARGET_COL].mean().sort_values() * 100
        else:
            cat_cols = [c for c in ["Gender", "City", "Diabetic", "Smoker"] if c in raw_df.columns]
            chosen   = st.selectbox("Select categorical column", cat_cols)
            rates_cat = raw_df.groupby(chosen)[TARGET_COL].mean().sort_values() * 100

        bar_colors = [C["bar5"], C["bar2"], C["bar3"], C["bar4"], C["bar1"]][:len(rates_cat)]
        fig2, ax2 = plt.subplots(figsize=(6.5, 3.8))
        bars = ax2.barh(rates_cat.index, rates_cat.values, color=bar_colors,
                        height=0.55, edgecolor="none")
        for bar, val in zip(bars, rates_cat.values):
            ax2.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                     f"{val:.2f}%", va="center", fontsize=9.5, color=C["text"], fontweight="bold")
        ax2.set_xlabel("Heart Disease Rate (%)", color=C["muted"])
        ax2.set_xlim(0, max(rates_cat.values) * 1.2)
        ax2.spines[["top", "right", "left"]].set_visible(False)
        fig2.tight_layout()
        st.pyplot(fig2)

    st.markdown("---")

    # ── Numeric correlations + categorical selector ──
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Numeric Feature Correlations with Target")
        num_cols = eng_df.select_dtypes(include=[np.number]).columns.tolist()
        corr = eng_df[num_cols].corr()[TARGET_COL].drop(TARGET_COL).sort_values()
        bar_c = [C["red"] if v < 0 else C["green"] for v in corr.values]
        fig3, ax3 = plt.subplots(figsize=(5.5, 4))
        ax3.barh(corr.index, corr.values, color=bar_c, height=0.6, edgecolor="none")
        ax3.axvline(0, color=C["muted"], linewidth=0.8, linestyle="--")
        ax3.set_xlabel("Pearson Correlation")
        ax3.spines[["top", "right", "left"]].set_visible(False)
        fig3.tight_layout()
        st.pyplot(fig3)
        st.caption("⚠️ All values near zero — no strong numeric signal in this dataset.")

    with col_b:
        st.subheader("Heart Disease Rate by Category")
        cat_cols2 = [c for c in ["Gender", "City", "Diabetic", "Smoker", "Diagnosis_Code"] if c in raw_df.columns]
        chosen2   = st.selectbox("Select column", cat_cols2, key="cat2")
        rates2    = raw_df.groupby(chosen2)[TARGET_COL].mean().sort_values() * 100
        fig4, ax4 = plt.subplots(figsize=(5.5, 4))
        ax4.barh(rates2.index.astype(str), rates2.values,
                 color=C["bar4"], height=0.55, edgecolor="none")
        for i, val in enumerate(rates2.values):
            ax4.text(val + 0.2, i, f"{val:.1f}%", va="center", fontsize=9, color=C["text"])
        ax4.set_xlabel("Heart Disease Rate (%)")
        ax4.spines[["top", "right", "left"]].set_visible(False)
        fig4.tight_layout()
        st.pyplot(fig4)


# ══════════════════════════════════════════════════════════════════════
#  PAGE 2 — TRAIN & COMPARE MODELS
# ══════════════════════════════════════════════════════════════════════
elif page == "🤖  Train & Compare Models":
    st.header("Model Training & Comparison")

    if st.button("🚀  Start Training (8–9 models)", type="primary"):
        with st.spinner("Training all models — this takes ~30 seconds..."):
            comparison, fitted, best_name, test_data, roc_data, num_f, cat_f = train_all_models(eng_df)
        st.session_state.update({
            "comparison": comparison, "fitted": fitted, "best_name": best_name,
            "test_data": test_data,   "roc_data": roc_data,
            "num_f": num_f,           "cat_f": cat_f,
        })
        st.success("✅  Training complete!")

    if "comparison" not in st.session_state:
        st.info("Click **Start Training** to train all models and view results.")
        st.stop()

    comparison = st.session_state["comparison"]
    best_name  = st.session_state["best_name"]
    best_auc   = comparison.iloc[0]["ROC_AUC"]

    # KPI row
    st.markdown("<br/>", unsafe_allow_html=True)
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    kpi(mc1, "Models Trained",   str(len(comparison)),                    C["cyan"])
    kpi(mc2, "Best Model",       best_name.split()[0],                    C["green"])
    kpi(mc3, "Best ROC-AUC",     f"{best_auc:.3f}",                       C["orange"])
    kpi(mc4, "Best Accuracy",    f"{comparison.iloc[0]['Accuracy']:.1%}",  C["purple"])
    kpi(mc5, "Best F1 Score",    f"{comparison['F1'].max():.3f}",          C["red"])

    if best_auc < 0.55:
        st.warning(
            "⚠️  All models score near AUC = 0.50 (random chance). "
            "This dataset has no learnable signal for the target — see README for details."
        )
    st.markdown("<br/>", unsafe_allow_html=True)

    # Results table
    st.subheader("Full Results Table")
    st.dataframe(
        comparison.style
            .format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]})
            .background_gradient(subset=["ROC_AUC"], cmap="RdYlGn"),
        use_container_width=True,
    )

    st.markdown("---")
    left, right = st.columns(2)

    # ROC curves
    with left:
        st.subheader("ROC Curves — All Models")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for i, (name, (fpr, tpr)) in enumerate(st.session_state["roc_data"].items()):
            auc_val = comparison.loc[comparison["Model"] == name, "ROC_AUC"].values[0]
            ax.plot(fpr, tpr, linewidth=1.8, color=CHART_PAL[i % len(CHART_PAL)],
                    label=f"{name} ({auc_val:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=C["muted"], linewidth=1, label="Random (0.500)")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves", fontweight="bold")
        ax.legend(fontsize=6.5, facecolor=C["surface2"], edgecolor=C["border"],
                  labelcolor=C["text"], loc="lower right")
        fig.tight_layout(); st.pyplot(fig)

    # Bar comparison
    with right:
        st.subheader("Metrics Comparison")
        fig2, ax2 = plt.subplots(figsize=(5.5, 4.5))
        comparison.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].plot(
            kind="bar", ax=ax2, color=CHART_PAL[:5], width=0.7, edgecolor="none"
        )
        ax2.legend(fontsize=8, facecolor=C["surface2"], edgecolor=C["border"],
                   labelcolor=C["text"], loc="upper right")
        ax2.set_ylim(0, 1.05)
        ax2.axhline(0.5, color=C["muted"], linewidth=0.8, linestyle="--")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        ax2.set_xlabel("")
        fig2.tight_layout(); st.pyplot(fig2)

    st.markdown("---")

    # Model deep-dive
    st.subheader("Model Deep-Dive")
    chosen_model = st.selectbox("Select a model for detailed report", comparison["Model"].tolist())
    pipe   = st.session_state["fitted"][chosen_model]
    X_test, y_test = st.session_state["test_data"]
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Classification Report — {chosen_model}**")
        st.code(classification_report(y_test, y_pred, digits=3,
                                      target_names=["No Disease", "Heart Disease"]))
    with d2:
        cm = confusion_matrix(y_test, y_pred)
        fig3, ax3 = plt.subplots(figsize=(4, 3.5))
        cmap = sns.light_palette(C["red"], as_cmap=True)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax3,
                    annot_kws={"fontweight": "bold", "fontsize": 13},
                    xticklabels=["No Disease", "Heart Disease"],
                    yticklabels=["No Disease", "Heart Disease"],
                    cbar=False, linewidths=1.5, linecolor=C["surface"])
        ax3.set_xlabel("Predicted", fontsize=10)
        ax3.set_ylabel("Actual",    fontsize=10)
        ax3.set_title("Confusion Matrix", fontweight="bold")
        fig3.tight_layout(); st.pyplot(fig3)


# ══════════════════════════════════════════════════════════════════════
#  PAGE 3 — PREDICT NEW PATIENT
# ══════════════════════════════════════════════════════════════════════
else:
    st.header("Predict New Patient")

    if "fitted" not in st.session_state:
        st.warning("⚠️  Please train the models first from the **Train & Compare Models** page.")
        st.stop()

    comparison  = st.session_state["comparison"]
    model_name  = st.selectbox("Select model for prediction", comparison["Model"].tolist(), index=0)
    pipe        = st.session_state["fitted"][model_name]

    tab1, tab2 = st.tabs(["✍️  Manual Input", "📁  Batch File Upload"])

    # ── Tab 1: manual ──
    with tab1:
        st.markdown(f"<div style='color:{C['muted']};margin-bottom:12px;'>Fill in the patient details below and click Predict.</div>",
                    unsafe_allow_html=True)
        with st.form("manual_predict"):
            c1, c2, c3 = st.columns(3)
            age       = c1.number_input("Age",            1, 120, 45)
            gender    = c2.selectbox("Gender",            ["Male", "Female"])
            city      = c3.selectbox("City",              sorted(raw_df["City"].unique()))
            bmi       = c1.number_input("BMI",            10.0, 60.0, 24.0)
            systolic  = c2.number_input("Systolic BP",    70, 220, 120)
            diastolic = c3.number_input("Diastolic BP",   40, 150, 80)
            heart_rate   = c1.number_input("Heart Rate",      30, 220, 75)
            cholesterol  = c2.number_input("Cholesterol",     100, 400, 190)
            diabetic     = c3.selectbox("Diabetic",           ["No", "Yes"])
            smoker       = c1.selectbox("Smoker",             ["No", "Yes", "Former"])
            medications  = c2.selectbox("Medications",        sorted(raw_df["Medications"].unique()))
            followup     = c3.selectbox("Follow-Up Period",   ["14 days", "30 days"])
            diag_code    = c1.selectbox("Diagnosis Code",     sorted(raw_df["Diagnosis_Code"].unique()))
            days_visit   = c2.number_input("Days Since Last Visit", 0, 5000, 180)
            submitted = st.form_submit_button("🔮  Predict", type="primary")

        if submitted:
            row = pd.DataFrame([{
                "Age": age, "Gender": gender, "City": city, "BMI": bmi,
                "Systolic_BP": systolic, "Diastolic_BP": diastolic,
                "Pulse_Pressure": systolic - diastolic,
                "Heart_Rate": heart_rate, "Cholesterol_Level": cholesterol,
                "Diabetic": diabetic, "Smoker": smoker, "Medications": medications,
                "Follow_Up_Days": int(followup.split()[0]),
                "Diagnosis_Code": diag_code, "Days_Since_Visit": days_visit,
                "Notes": "No Notes",
            }])
            num_f, cat_f = st.session_state["num_f"], st.session_state["cat_f"]
            for col in num_f + cat_f:
                if col not in row.columns:
                    row[col] = np.nan
            row = row[num_f + cat_f]

            proba = pipe.predict_proba(row)[0, 1]
            pred  = pipe.predict(row)[0]

            st.markdown("<br/>", unsafe_allow_html=True)
            if pred == 1:
                st.markdown(f"""
<div class="result-positive">
  ⚠️  Heart Disease Detected — Risk Probability: {proba*100:.1f}%
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div class="result-negative">
  ✅  No Heart Disease Detected — Risk Probability: {proba*100:.1f}%
</div>""", unsafe_allow_html=True)

            # risk gauge
            st.markdown(f"""
<div style="margin-top:16px;background:{C['surface']};border:1px solid {C['border']};
            border-radius:10px;padding:14px 18px;">
  <div style="font-size:0.78rem;color:{C['muted']};margin-bottom:8px;letter-spacing:0.5px;">RISK PROBABILITY</div>
  <div style="background:{C['surface2']};border-radius:6px;height:14px;overflow:hidden;">
    <div style="width:{proba*100:.1f}%;height:100%;
                background:linear-gradient(90deg,{C['green']},{C['orange']},{C['red']});
                border-radius:6px;transition:width 0.6s ease;"></div>
  </div>
  <div style="display:flex;justify-content:space-between;margin-top:5px;font-size:0.75rem;color:{C['muted']};">
    <span>0%</span><span style="color:{C['orange']};font-weight:700;">{proba*100:.1f}%</span><span>100%</span>
  </div>
</div>""", unsafe_allow_html=True)

            st.caption("⚠️  Disclaimer: This model is not validated for real clinical use. AUC ≈ 0.5 means predictions are near-random on this dataset.")

    # ── Tab 2: batch ──
    with tab2:
        st.markdown("Upload an Excel/CSV file with the same columns as the original dataset (without the Heart_Disease column).")
        batch_file = st.file_uploader("Choose file", type=["xlsx", "csv"], key="batch")
        if batch_file is not None:
            batch_raw = pd.read_excel(batch_file) if batch_file.name.endswith("xlsx") else pd.read_csv(batch_file)
            batch_eng = engineer_features(batch_raw)
            num_f, cat_f = st.session_state["num_f"], st.session_state["cat_f"]
            for col in num_f + cat_f:
                if col not in batch_eng.columns:
                    batch_eng[col] = np.nan
            batch_eng = batch_eng[num_f + cat_f]

            preds  = pipe.predict(batch_eng)
            probas = pipe.predict_proba(batch_eng)[:, 1]
            out    = batch_raw.copy()
            out["Predicted_Heart_Disease"] = preds
            out["Risk_Probability_%"]      = (probas * 100).round(2)
            st.dataframe(out, use_container_width=True)

            csv_buf = io.StringIO()
            out.to_csv(csv_buf, index=False)
            st.download_button(
                "⬇️  Download Predictions CSV",
                csv_buf.getvalue(), "predictions.csv", "text/csv",
            )
