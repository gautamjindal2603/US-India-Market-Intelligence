from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve, average_precision_score
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "us_india_dataset.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
CV_PATH = ROOT / "models" / "model_metrics.csv"
EVAL_PATH = ROOT / "models" / "model_evaluation.json"
PRED_PATH = ROOT / "models" / "holdout_predictions.csv"

st.set_page_config(page_title="US–India Market Intelligence", page_icon="📈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #080f1b;
  --panel: #101c2d;
  --panel-2: #14243a;
  --line: rgba(148, 172, 203, .17);
  --muted: #93a7bf;
  --text: #edf4ff;
  --cyan: #49d6d0;
  --blue: #5b9cff;
  --green: #35d39a;
  --red: #ff6b7a;
}
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
}
.stApp {
  background:
    radial-gradient(ellipse at 78% 0%, rgba(42, 113, 163, .16), transparent 36%),
    radial-gradient(ellipse at 8% 12%, rgba(40, 178, 160, .08), transparent 30%),
    var(--bg);
  color: var(--text);
}
.block-container {
  padding-top: 1.7rem;
  padding-bottom: 3rem;
  max-width: 1480px;
}
h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif !important;
  letter-spacing: -.035em;
  color: #f4f8ff;
}
h1 { font-size: 2.35rem !important; font-weight: 700 !important; }
h2 { font-size: 1.65rem !important; }
h3 { font-size: 1.22rem !important; }
p, label, li { color: #c8d5e6; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1929 0%, #0a1422 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
  font-family: 'Space Grotesk', sans-serif;
  color: #f5f8ff;
}
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(21, 39, 61, .96), rgba(14, 27, 44, .96));
  border: 1px solid rgba(112, 154, 198, .23);
  border-radius: 17px;
  padding: 17px 19px;
  box-shadow: 0 12px 30px rgba(0,0,0,.12);
  min-height: 112px;
}
[data-testid="stMetricLabel"] { color: #9eb5ce !important; font-size: .86rem; }
[data-testid="stMetricValue"] {
  color: #f4f8ff !important;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.9rem !important;
}
[data-testid="stMetricDelta"] { font-size: .78rem; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--line) !important;
  border-radius: 17px !important;
}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 11px;
  border: 1px solid rgba(91, 156, 255, .35);
  background: linear-gradient(110deg, #2477db, #2364bd);
  color: white;
  font-weight: 700;
  min-height: 2.75rem;
  transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  border-color: #75b5ff;
  background: linear-gradient(110deg, #3188ee, #2c72d0);
  transform: translateY(-1px);
}
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div,
.stNumberInput input {
  background: #111f32 !important;
  border-color: rgba(148, 172, 203, .22) !important;
  border-radius: 10px !important;
  color: #f0f6ff !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--line);
  border-radius: 13px;
  overflow: hidden;
}
hr { border-color: var(--line) !important; }
div[data-testid="stAlert"] { border-radius: 13px; border: 1px solid var(--line); }
.hero {
  position: relative;
  overflow: hidden;
  padding: 2rem 2.1rem;
  border-radius: 22px;
  background:
    radial-gradient(circle at 88% 20%, rgba(73,214,208,.19), transparent 24%),
    linear-gradient(115deg, #142b45 0%, #132a43 48%, #103b42 100%);
  border: 1px solid rgba(104, 180, 208, .3);
  margin-bottom: 1.25rem;
  box-shadow: 0 18px 50px rgba(0,0,0,.2);
}
.hero h1 { font-size: 2.35rem; margin: 0; color: #f6fbff; }
.hero p { margin: .65rem 0 0; color: #b9d0e4; font-size: 1.02rem; max-width: 780px; }
.hero-kicker {
  color: var(--cyan); text-transform: uppercase; letter-spacing: .14em;
  font-size: .72rem; font-weight: 700; margin-bottom: .65rem;
}
.section-eyebrow {
  color: var(--cyan); font-size: .72rem; letter-spacing: .13em;
  text-transform: uppercase; font-weight: 700; margin-bottom: .35rem;
}
.panel {
  background: linear-gradient(145deg, rgba(18, 34, 54, .95), rgba(13, 26, 43, .95));
  border: 1px solid var(--line);
  border-radius: 17px;
  padding: 1.1rem 1.25rem;
}
.panel-title { color: #edf5ff; font-weight: 700; font-size: 1.02rem; }
.panel-subtitle { color: var(--muted); font-size: .82rem; margin-top: .2rem; }
.status-pill {
  display: inline-block; padding: .32rem .7rem; border-radius: 999px;
  color: #7ce6c2; background: rgba(53,211,154,.11);
  border: 1px solid rgba(53,211,154,.25); font-size: .74rem; font-weight: 700;
}
.note { color: var(--muted); font-size: .86rem; }
[data-testid="stCaptionContainer"] { color: #8fa5bf; }

.terminal-topbar{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.75rem 1rem;margin-bottom:1rem;border-radius:13px;background:rgba(13,25,41,.9);border:1px solid rgba(148,172,203,.16)}
.brand-lockup{display:flex;align-items:center;gap:.7rem;color:#f3f7ff;font-weight:700;letter-spacing:.02em}
.brand-mark{display:inline-flex;align-items:center;justify-content:center;width:35px;height:35px;border-radius:10px;background:linear-gradient(145deg,#1b8d91,#2366b6);color:white;font-size:1.05rem;box-shadow:0 5px 18px rgba(39,145,170,.25)}
.topbar-meta{color:#8fa5bf;font-size:.76rem;text-align:right}
.market-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.7rem;margin:.9rem 0 1.3rem}
.market-chip{background:linear-gradient(145deg,rgba(18,34,54,.96),rgba(12,25,41,.96));border:1px solid rgba(148,172,203,.17);border-radius:13px;padding:.8rem .95rem}
.market-chip-label{color:#8fa8c2;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;font-weight:700}
.market-chip-value{color:#f4f8ff;font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:600;margin-top:.22rem}
.market-chip-foot{color:#8fa5bf;font-size:.7rem;margin-top:.1rem}
.hero{padding:2.15rem 2.2rem;min-height:190px;background:radial-gradient(ellipse at 82% 8%,rgba(73,214,208,.22),transparent 27%),radial-gradient(ellipse at 100% 100%,rgba(91,156,255,.18),transparent 38%),linear-gradient(112deg,#10243b 0%,#142d49 55%,#103b43 100%)}
.hero:after{content:"";position:absolute;width:250px;height:250px;right:5%;top:-115px;border:1px solid rgba(130,220,224,.13);border-radius:50%;box-shadow:0 0 0 28px rgba(130,220,224,.025),0 0 0 58px rgba(130,220,224,.02);pointer-events:none}
.hero h1{max-width:850px;line-height:1.12}.hero p{line-height:1.65}
[data-testid="stMetric"]{transition:transform .18s ease,border-color .18s ease}
[data-testid="stMetric"]:hover{transform:translateY(-2px);border-color:rgba(73,214,208,.38)}
@media(max-width:800px){.market-strip{grid-template-columns:repeat(2,minmax(0,1fr))}.hero{padding:1.4rem}.hero h1{font-size:1.8rem!important}.terminal-topbar{align-items:flex-start;flex-direction:column}.topbar-meta{text-align:left}}
</style>
""", unsafe_allow_html=True)

if not DATA_PATH.exists():
    st.error("Dataset not found. Keep dataset/us_india_dataset.csv inside the project folder.")
    st.stop()
if not MODEL_PATH.exists() or not EVAL_PATH.exists():
    st.warning("Evaluation files are missing. Run `py train_model.py` from the project root, then refresh.")
    st.stop()

df = pd.read_csv(DATA_PATH)
df["india_date"] = pd.to_datetime(df["india_date"], errors="coerce")
bundle = joblib.load(MODEL_PATH)
model, features, model_name = bundle["model"], bundle["features"], bundle["model_name"]
evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
cv = pd.read_csv(CV_PATH) if CV_PATH.exists() else pd.DataFrame()
holdout = pd.read_csv(PRED_PATH) if PRED_PATH.exists() else pd.DataFrame()

def chart():
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#111a26")
    ax.set_facecolor("#111a26")
    ax.tick_params(colors="#d9e3ee")
    for sp in ax.spines.values():
        sp.set_color("#52657a")
    ax.xaxis.label.set_color("#d9e3ee")
    ax.yaxis.label.set_color("#d9e3ee")
    ax.title.set_color("#f5f7fa")
    return fig, ax

st.sidebar.markdown(
    "<div style='padding:.35rem 0 1rem 0;'>"
    "<div style='display:flex;align-items:center;gap:.65rem;margin-bottom:.9rem;'>"
    "<div class='brand-mark'>↗</div><div><div style='font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;color:#49d6d0;font-weight:700;'>MACRO RESEARCH</div>"
    "<div style='font-family:Space Grotesk,sans-serif;font-size:1.22rem;font-weight:700;color:#f4f8ff;'>US <span style='color:#49d6d0;'>→</span> India</div></div></div>"
    "<div style='color:#93a7bf;font-size:.82rem;line-height:1.5;'>Overnight signals · Nifty 50 opening direction</div>"
    "<div style='margin-top:1rem;'><span class='status-pill'>● HISTORICAL RESEARCH MODE</span></div>"
    "</div>",
    unsafe_allow_html=True
)
page = st.sidebar.radio("Project sections", [
    "Executive Overview", "Exploratory Analysis", "Model Evaluation",
    "Prediction Lab", "Dataset & Methodology"
])
st.sidebar.divider()
st.sidebar.caption("Academic research only • Not financial advice")

st.markdown(
    "<div class='terminal-topbar'><div class='brand-lockup'><span class='brand-mark'>↗</span>"
    "<span>GLOBAL MARKETS <span style='color:#49d6d0;'>/</span> INDIA OPEN</span></div>"
    "<div class='topbar-meta'>RESEARCH TERMINAL&nbsp; • &nbsp;HISTORICAL DATA&nbsp; • &nbsp;NO LIVE FEED</div></div>",
    unsafe_allow_html=True
)

if page == "Executive Overview":
    st.markdown(f"""<div class="hero">
    <div class="hero-kicker">GLOBAL MARKETS · INDIA OPEN</div>
    <h1>US–India Market Intelligence</h1>
    <p>Understand how overnight global market movements relate to the next Nifty 50 opening direction — through data exploration, model evaluation and scenario testing.</p>
    <div style="margin-top:1.2rem;"><span class="status-pill">● HISTORICAL DATASET</span></div>
    </div>""", unsafe_allow_html=True)
    latest = df.sort_values("india_date").iloc[-1]
    latest_date = pd.to_datetime(latest["india_date"]).strftime("%d %b %Y")
    def pct_label(value):
        return f"{float(value):+.2%}" if pd.notna(value) else "N/A"
    st.markdown(
        "<div class='market-strip'>"
        f"<div class='market-chip'><div class='market-chip-label'>S&P 500 move</div><div class='market-chip-value'>{pct_label(latest.get('sp500_chg'))}</div><div class='market-chip-foot'>Latest historical session</div></div>"
        f"<div class='market-chip'><div class='market-chip-label'>Nasdaq move</div><div class='market-chip-value'>{pct_label(latest.get('nasdaq_chg'))}</div><div class='market-chip-foot'>Latest historical session</div></div>"
        f"<div class='market-chip'><div class='market-chip-label'>VIX change</div><div class='market-chip-value'>{pct_label(latest.get('vix_chg'))}</div><div class='market-chip-foot'>Latest historical session</div></div>"
        f"<div class='market-chip'><div class='market-chip-label'>Data through</div><div class='market-chip-value'>{latest_date}</div><div class='market-chip-foot'>Not a live market quote</div></div>"
        "</div>",
        unsafe_allow_html=True
    )
    st.markdown("<div class='section-eyebrow'>PROJECT SNAPSHOT</div>", unsafe_allow_html=True)
    st.caption("Academic research prototype. Predictions are uncertain and must not be used as trading advice.")
    a,b,c,d = st.columns(4)
    a.metric("Observations", f"{len(df):,}")
    b.metric("Input signals", str(len(features)))
    c.metric("Final holdout accuracy", f"{evaluation['accuracy']:.1%}")
    with d:
        st.markdown(
            f"<div style='background:#172334;border:1px solid #2b4057;padding:14px 16px;border-radius:13px;min-height:92px;'>"
            f"<div style='color:#b7c7d9;font-size:0.9rem;'>Selected model</div>"
            f"<div style='color:#f4f7fb;font-size:1.45rem;font-weight:600;margin-top:8px;'>{model_name}</div></div>",
            unsafe_allow_html=True
        )
    st.markdown("<div class='section-eyebrow' style='margin-top:1.2rem;'>MODEL PERFORMANCE</div>", unsafe_allow_html=True)
    st.subheader("Model performance at a glance")
    a,b,c = st.columns(3)
    a.metric("Balanced accuracy", f"{evaluation['balanced_accuracy']:.1%}")
    b.metric("F1 score (UP)", f"{evaluation['f1_up']:.3f}")
    c.metric("ROC-AUC", f"{evaluation['roc_auc']:.3f}")
    st.info(f"Final untouched test period: **{evaluation['holdout_start_date']} to {evaluation['holdout_end_date']}**. Models were selected using expanding-window time-series cross-validation on earlier observations.")
    l,r = st.columns(2)
    with l:
        st.markdown("#### Historical opening direction")
        counts = df["nifty_up"].value_counts().reindex([0,1], fill_value=0)
        fig,ax = chart()
        ax.bar(["DOWN","UP"], counts.values)
        ax.set_ylabel("Observations"); ax.set_title("Target class distribution")
        st.pyplot(fig, use_container_width=True)
    with r:
        st.markdown("#### Historical opening-gap profile")
        fig,ax = chart()
        ax.hist(df["nifty_gap"].dropna(), bins=35)
        ax.set_xlabel("Opening gap"); ax.set_ylabel("Frequency")
        ax.set_title("Nifty gap distribution")
        st.pyplot(fig, use_container_width=True)
    st.markdown("#### Latest available observations")
    st.dataframe(df.tail(8), use_container_width=True, hide_index=True)

elif page == "Exploratory Analysis":
    st.title("Exploratory Analysis")
    st.markdown("<div class='section-eyebrow'>UNDERSTAND THE DATA</div>", unsafe_allow_html=True)
    st.write("Explore distributions, market relationships and how selected indicators vary across the UP/DOWN target classes.")
    indicators = [c for c in features if c in df.columns]
    selected = st.multiselect("Select indicators", indicators, default=indicators[:3])
    if selected:
        fig, ax = chart()
        df[selected].plot(ax=ax, linewidth=1)
        ax.set_title("Indicator values by observation")
        ax.set_xlabel("Chronological observation")
        ax.set_ylabel("Recorded change / feature value")
        ax.legend(facecolor="#172334", labelcolor="#f0f4f8")
        st.pyplot(fig, use_container_width=True)

    st.markdown("### Feature distribution")
    dist_feature = st.selectbox("Choose a feature to inspect", indicators, index=0)
    left, right = st.columns(2)
    with left:
        fig, ax = chart()
        values = pd.to_numeric(df[dist_feature], errors="coerce").dropna()
        ax.hist(values, bins=35, edgecolor="#d9e3ee", alpha=.85)
        ax.set_title(f"Distribution of {dist_feature}")
        ax.set_xlabel(dist_feature)
        ax.set_ylabel("Frequency")
        st.pyplot(fig, use_container_width=True)
    with right:
        fig, ax = chart()
        down = df.loc[df["nifty_up"] == 0, dist_feature].dropna()
        up = df.loc[df["nifty_up"] == 1, dist_feature].dropna()
        ax.boxplot([down, up], tick_labels=["DOWN", "UP"], patch_artist=False)
        ax.set_title(f"{dist_feature} by Nifty opening class")
        ax.set_ylabel(dist_feature)
        st.pyplot(fig, use_container_width=True)

    st.markdown("### Correlation with target")
    target_corr = (df[indicators + ["nifty_up"]].corr(numeric_only=True)["nifty_up"]
                   .drop("nifty_up").dropna().sort_values())
    fig, ax = chart()
    target_corr.plot(kind="barh", ax=ax)
    ax.axvline(0, color="#d9e3ee", linewidth=.8)
    ax.set_title("Pearson correlation of predictors with nifty_up")
    ax.set_xlabel("Correlation (-1 to +1)")
    st.pyplot(fig, use_container_width=True)
    st.caption("These are univariate linear associations, not causal effects or proof of predictive usefulness.")

    st.subheader("Correlation heatmap")
    corr_cols = [c for c in features if c in df.select_dtypes(include=np.number).columns]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("#111a26")
    ax.set_facecolor("#111a26")
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=65, ha="right", color="#e1e8f0", fontsize=8)
    ax.set_yticklabels(corr_cols, color="#e1e8f0", fontsize=8)
    ax.set_title("Pearson correlation matrix", color="#f5f7fa")
    fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
    st.pyplot(fig, use_container_width=True)
    st.caption("The heatmap contains predictor features only; target and same-day Indian outcome columns are excluded. Correlation measures association, not causation. Highly correlated US equity indices may contain overlapping information.")

elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.markdown("<div class='section-eyebrow'>VALIDATION & PERFORMANCE</div>", unsafe_allow_html=True)
    st.info("Method: chronological 80/20 split. The latest 20% is held out. Model selection uses expanding-window TimeSeriesSplit on the earlier 80%; the final holdout is not used to select the model.")
    a,b,c,d,e = st.columns(5)
    a.metric("Accuracy", f"{evaluation['accuracy']:.1%}")
    b.metric("Balanced accuracy", f"{evaluation['balanced_accuracy']:.1%}")
    c.metric("Precision (UP)", f"{evaluation['precision_up']:.1%}")
    d.metric("Recall (UP)", f"{evaluation['recall_up']:.1%}")
    e.metric("ROC-AUC", f"{evaluation['roc_auc']:.3f}")
    st.markdown("#### Cross-validation model selection")
    if not cv.empty:
        st.dataframe(cv.style.format({c:"{:.3f}" for c in cv.columns if c!="Model"}), use_container_width=True, hide_index=True)
        st.markdown("#### Cross-validation comparison")
        metric_choice = st.selectbox(
            "Compare models using",
            ["CV Balanced Accuracy", "CV F1", "CV ROC-AUC"],
            index=0
        )
        plot_cv = cv.sort_values(metric_choice)
        fig, ax = chart()
        ax.barh(plot_cv["Model"], plot_cv[metric_choice])
        ax.set_xlim(0, 1)
        ax.set_xlabel(metric_choice)
        ax.set_title("Model selection scores (development period only)")
        st.pyplot(fig, use_container_width=True)
    st.markdown("#### Holdout baselines")
    baseline_rows = [
        {"Baseline":"Majority-class baseline","Accuracy":evaluation["majority_baseline_accuracy"],
         "Balanced accuracy":evaluation["majority_baseline_balanced_accuracy"]},
    ]
    if "sp500_sign_baseline_accuracy" in evaluation:
        baseline_rows.append({"Baseline":"S&P 500 sign heuristic","Accuracy":evaluation["sp500_sign_baseline_accuracy"],"Balanced accuracy":np.nan})
    baseline_df = pd.DataFrame(baseline_rows)
    st.dataframe(baseline_df.style.format({"Accuracy":"{:.1%}","Balanced accuracy":"{:.1%}"}), use_container_width=True, hide_index=True)
    baseline_acc = evaluation["majority_baseline_accuracy"]
    lift_pp = (evaluation["accuracy"] - baseline_acc) * 100
    st.caption(f"Holdout accuracy is {lift_pp:+.1f} percentage points versus the majority-class baseline. Treat this as a modest historical result, not evidence of a dependable trading edge.")
    st.markdown("#### Confusion matrix — final holdout")
    cm = np.array(evaluation["confusion_matrix"])
    fig,ax = plt.subplots(figsize=(5.5,4.5))
    fig.patch.set_facecolor("#111a26"); ax.set_facecolor("#111a26")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1], labels=["DOWN","UP"]); ax.set_yticks([0,1], labels=["DOWN","UP"])
    ax.set_xlabel("Predicted", color="#e4ebf2"); ax.set_ylabel("Actual", color="#e4ebf2")
    ax.set_title("Confusion matrix (TN, FP / FN, TP)", color="#f5f7fa")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white",fontsize=14,fontweight="bold")
    ax.tick_params(colors="#e4ebf2")
    st.pyplot(fig, use_container_width=False)
    # Threshold-independent diagnostics are calculated from the untouched holdout predictions.
    if not holdout.empty and {"actual", "probability_up"}.issubset(holdout.columns):
        y_true = holdout["actual"].astype(int).to_numpy()
        y_score = holdout["probability_up"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        avg_precision = average_precision_score(y_true, y_score)
        st.markdown("#### Threshold-independent performance")
        left, right = st.columns(2)
        with left:
            fig, ax = chart()
            ax.plot(fpr, tpr, linewidth=2, label=f"Model (AUC = {evaluation['roc_auc']:.3f})")
            ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Random ranking")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
            ax.set_title("ROC curve — final holdout")
            ax.legend(facecolor="#172334", labelcolor="#f0f4f8")
            st.pyplot(fig, use_container_width=True)
        with right:
            fig, ax = chart()
            ax.plot(recall, precision, linewidth=2, label=f"Model (AP = {avg_precision:.3f})")
            prevalence = float(np.mean(y_true))
            ax.axhline(prevalence, linestyle="--", linewidth=1, label=f"Positive-class prevalence = {prevalence:.2f}")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
            ax.set_title("Precision–recall curve — final holdout")
            ax.legend(facecolor="#172334", labelcolor="#f0f4f8")
            st.pyplot(fig, use_container_width=True)
        st.caption("ROC-AUC and average precision summarize ranking across thresholds. They do not establish calibrated probabilities or profitable trading performance.")

        if "india_date" in holdout.columns:
            timeline = holdout.copy()
            timeline["india_date"] = pd.to_datetime(timeline["india_date"], errors="coerce")
            timeline = timeline.dropna(subset=["india_date"]).sort_values("india_date")
            if not timeline.empty:
                timeline["correct"] = (timeline["actual"].astype(int) == timeline["predicted"].astype(int)).astype(int)
                timeline["rolling_accuracy"] = timeline["correct"].rolling(50, min_periods=10).mean()
                st.markdown("#### Holdout performance over time")
                fig, ax = chart()
                ax.plot(timeline["india_date"], timeline["rolling_accuracy"], linewidth=1.8)
                ax.axhline(0.5, linestyle="--", linewidth=1, label="50% reference")
                ax.set_ylim(0, 1)
                ax.set_ylabel("Rolling accuracy")
                ax.set_xlabel("India trading date")
                ax.set_title("50-observation rolling accuracy (10-observation minimum)")
                ax.legend(facecolor="#172334", labelcolor="#f0f4f8")
                fig.autofmt_xdate()
                st.pyplot(fig, use_container_width=True)
                st.caption("Rolling accuracy is descriptive and can fluctuate substantially in a 50-observation window. The final holdout remains one chronological test period.")

    st.markdown("#### Feature contribution")
    estimator = model.named_steps["model"] if hasattr(model,"named_steps") else model
    if hasattr(estimator,"feature_importances_"):
        importance = pd.Series(estimator.feature_importances_, index=features).sort_values()
        fig,ax = chart(); importance.plot(kind="barh",ax=ax)
        ax.set_title("Tree-model feature importance"); ax.set_xlabel("Importance")
        st.pyplot(fig,use_container_width=True)
    elif hasattr(estimator,"coef_"):
        importance = pd.Series(np.abs(estimator.coef_[0]), index=features).sort_values()
        fig,ax = chart(); importance.plot(kind="barh",ax=ax)
        ax.set_title("Absolute logistic-regression coefficients"); ax.set_xlabel("Absolute coefficient")
        st.pyplot(fig,use_container_width=True)
    st.caption("Tree impurity importance and absolute coefficients are model-specific diagnostics. They do not establish causality or the direction of an effect.")
    if not holdout.empty:
        st.download_button("Download final holdout predictions", holdout.to_csv(index=False),
                           "holdout_predictions.csv", "text/csv")

elif page == "Prediction Lab":
    st.title("Prediction Lab")
    st.markdown("<div class='section-eyebrow'>INTERACTIVE SCENARIO TESTING</div>", unsafe_allow_html=True)
    st.write("Test hypothetical overnight market conditions using the trained classifier. Inputs start from historical medians and can be edited before running a scenario.")
    st.info("Historical research environment · The app does not fetch current US market prices or issue trading signals.")

    feature_help = {
        "sp500_chg": "Overnight percentage change in the S&P 500 input series.",
        "nasdaq_chg": "Overnight percentage change in the Nasdaq input series.",
        "dow_chg": "Overnight percentage change in the Dow Jones input series.",
        "vix_chg": "Change in the VIX volatility indicator.",
        "us10y_chg": "Change in the US 10-year Treasury yield input.",
        "dxy_chg": "Change in the US Dollar Index (DXY).",
        "crude_chg": "Change in the crude-oil price input.",
        "gold_chg": "Change in the gold price input.",
        "usdinr_chg": "Change in the USD/INR exchange-rate input.",
        "nikkei_chg": "Change in the Nikkei market index.",
        "hangseng_chg": "Change in the Hang Seng market index.",
        "sp500_vol5": "Five-observation S&P 500 volatility feature supplied in the dataset.",
        "sp500_mom5": "Five-observation S&P 500 momentum feature supplied in the dataset."
    }
    medians = df[features].median(numeric_only=True)
    scenario = st.selectbox(
        "Load a hypothetical scenario",
        ["Historical median (default)", "Positive global risk sentiment", "Negative global risk sentiment", "Elevated volatility"],
        help="Scenarios are illustrative combinations based on historical feature quantiles, not forecasts or actual market conditions."
    )
    defaults = medians.copy()
    if scenario == "Positive global risk sentiment":
        for f in ["sp500_chg", "nasdaq_chg", "dow_chg", "nikkei_chg", "hangseng_chg", "sp500_mom5"]:
            if f in features: defaults[f] = df[f].quantile(.75)
        if "vix_chg" in features: defaults["vix_chg"] = df["vix_chg"].quantile(.25)
    elif scenario == "Negative global risk sentiment":
        for f in ["sp500_chg", "nasdaq_chg", "dow_chg", "nikkei_chg", "hangseng_chg", "sp500_mom5"]:
            if f in features: defaults[f] = df[f].quantile(.25)
        if "vix_chg" in features: defaults["vix_chg"] = df["vix_chg"].quantile(.75)
    elif scenario == "Elevated volatility":
        for f in ["vix_chg", "sp500_vol5"]:
            if f in features: defaults[f] = df[f].quantile(.90)

    st.caption("Scenario values are quantile-based examples. You can edit every value before submitting.")
    with st.form("predict"):
        inputs = {}
        left, right = st.columns(2)
        for i, feature in enumerate(features):
            with (left if i % 2 == 0 else right):
                lo = float(df[feature].quantile(.01))
                hi = float(df[feature].quantile(.99))
                val = float(np.clip(defaults[feature], min(lo, hi), max(lo, hi)))
                inputs[feature] = st.number_input(
                    feature,
                    value=val,
                    min_value=min(lo, hi),
                    max_value=max(lo, hi),
                    format="%.6f",
                    help=feature_help.get(feature, "Historical market indicator used by the model.")
                )
        submitted = st.form_submit_button("Estimate Nifty opening direction", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([inputs], columns=features)
        label = int(model.predict(row)[0])
        prob_up = float(model.predict_proba(row)[0, 1])
        prob_down = 1.0 - prob_up
        margin = abs(prob_up - prob_down)
        left, right = st.columns(2)
        with left:
            if label == 1:
                st.success("### Model estimate: UP 📈")
            else:
                st.warning("### Model estimate: DOWN 📉")
        with right:
            st.metric("Estimated probability of UP", f"{prob_up:.1%}")
            st.metric("Estimated probability of DOWN", f"{prob_down:.1%}")
        st.progress(prob_up)
        if max(prob_up, prob_down) < 0.60:
            st.warning("The model scores are close. Treat this as a low-separation, uncertain estimate.")
        elif margin < 0.20:
            st.info("The model favours one class, but the score difference is still limited.")
        else:
            st.info("The model shows a clearer preference for one class on these inputs; this is not a guarantee.")
        st.caption("The displayed probabilities come from the classifier and have not been independently calibrated. The model is trained on historical data; no live market feed is connected. Academic estimate only, not financial advice.")
        st.markdown("**Interpretation:** UP means the classifier predicts `nifty_up = 1`; DOWN means it predicts `nifty_up = 0`. The estimate refers to the next Nifty 50 opening direction as defined by this dataset, not the full-day index return.")

else:
    st.title("Dataset & Methodology")
    st.markdown("<div class='section-eyebrow'>DATA TRANSPARENCY</div>", unsafe_allow_html=True)
    st.markdown("### Dataset summary")
    a,b,c = st.columns(3)
    a.metric("Rows", f"{len(df):,}"); b.metric("Columns", str(df.shape[1]))
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.markdown("### Predictors used")
    st.write(", ".join(features))
    st.markdown("### Target definition")
    st.write("`nifty_up`: 1 = UP, 0 = DOWN. `nifty_gap` and `nifty_ret` are excluded from predictors because they describe the Indian market outcome and could leak target information.")
    st.markdown("### Evaluation protocol")
    st.write("Chronological order is preserved. The earliest 80% is used for model development with expanding-window cross-validation. The latest 20% is reserved for one final evaluation.")
    st.markdown("### Feature engineering and preprocessing")
    st.markdown(
        "- The supplied market-change indicators are used as numeric predictors.\n"
        "- `sp500_vol5` and `sp500_mom5` are five-observation volatility and momentum features already present in the supplied dataset.\n"
        "- Numeric conversion is applied before model fitting; median imputation is included inside each model pipeline.\n"
        "- Standardization is included in the Logistic Regression pipeline.\n"
        "- The supplied dataset currently has no missing cells, but the imputation step makes the pipeline more robust to missing numeric inputs."
    )
    st.markdown("### Scope and limitations")
    st.markdown(
        "- This is a historical academic prototype; it does not fetch live market data.\n"
        "- Correlation and feature importance are descriptive, not causal.\n"
        "- Holdout performance is only modestly above the majority-class baseline.\n"
        "- No transaction costs, slippage, calibration study or executable trading strategy is included."
    )
    st.dataframe(df.tail(15), use_container_width=True, hide_index=True)
    st.download_button("Download source dataset", df.to_csv(index=False), "us_india_dataset.csv", "text/csv")
