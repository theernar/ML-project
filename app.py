"""Diabetes Risk Predictor — Team 56, Introduction to Machine Learning.

Loads the saved Logistic Regression pipeline (model.joblib) and predicts
whether a patient is likely to have diabetes. The model is NOT retrained here.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import features  # noqa: F401  (needed so joblib can unpickle the pipeline)
from features import FEATURES

HERE = Path(__file__).parent
TEAL, TEAL_DARK, ORANGE, MINT = "#14505F", "#0E3A46", "#D9601F", "#E9EFEE"
GREEN, RED = "#1F8A5B", "#C23B22"

st.set_page_config(page_title="Diabetes Risk Predictor · Team 56",
                   page_icon="🩺", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_metrics():
    return json.loads((HERE / "metrics.json").read_text())


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "diabetes.csv")


model = load_model()
metrics = load_metrics()
df = load_data()

# ---------------------------------------------------------------- styling
st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1200px;}}
.hero {{background: linear-gradient(135deg, {TEAL_DARK} 0%, {TEAL} 60%, #1D6B7D 100%);
  color: #fff; border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
  box-shadow: 0 12px 32px rgba(14,58,70,.18);}}
.hero h1 {{color:#fff; font-weight:700; font-size:2.5rem; margin:0 0 .5rem 0; line-height:1.15;}}
.hero p {{color:#D6E6E8; font-size:1.08rem; margin:0; max-width: 760px;}}
.hero .tag {{display:inline-block; background:rgba(255,255,255,.12); color:#fff;
  border:1px solid rgba(255,255,255,.25); border-radius:999px; padding:.25rem .8rem;
  font-size:.82rem; margin:0 .4rem .9rem 0;}}
.kpi {{background:#fff; border-radius:16px; padding:1.1rem 1.2rem; height:100%;
  border:1px solid #DCE5E4;}}
.kpi .v {{font-size:1.75rem; font-weight:700; color:{TEAL};}}
.kpi .l {{font-size:.88rem; color:#5B7078;}}
.result {{border-radius:20px; padding:1.6rem 1.8rem; color:#fff; margin-bottom: 1rem;}}
.result .lbl {{font-size:.9rem; letter-spacing:.08em; text-transform:uppercase; opacity:.85;}}
.result .big {{font-size:2.1rem; font-weight:700; margin:.2rem 0 .4rem 0;}}
.result .sub {{font-size:1rem; opacity:.95;}}
.pos {{background: linear-gradient(135deg, #A9311B, {RED});}}
.neg {{background: linear-gradient(135deg, #176B47, {GREEN});}}
.card {{background:#fff; border:1px solid #DCE5E4; border-radius:16px; padding:1.1rem 1.3rem; margin-bottom:.8rem;}}
.card h4 {{margin:0 0 .4rem 0; color:{ORANGE}; font-size:.8rem; letter-spacing:.08em; text-transform:uppercase;}}
.card p {{margin:0; color:#33474E;}}
.placeholder {{border:2px dashed #C5D3D2; border-radius:20px; padding:2.4rem 1.6rem;
  text-align:center; color:#5B7078; background:#fff;}}
.foot {{color:#7A8C92; font-size:.85rem; text-align:center; margin-top:2rem;}}
div.stButton > button[kind="primary"] {{font-size:1.1rem; font-weight:700; padding:.7rem 0;}}
.stTabs [data-baseweb="tab"] {{font-size:1rem; font-weight:500;}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- header
st.markdown("""
<div class="hero">
  <span class="tag">Team 56</span><span class="tag">Pima Indians Diabetes Database</span>
  <span class="tag">Logistic Regression</span>
  <h1>🩺 Diabetes Risk Predictor</h1>
  <p>This app predicts whether a patient is likely to have <b>diabetes (1)</b> or
  <b>no diabetes (0)</b> from eight routine medical measurements, using our trained
  Logistic Regression model. It is a screening aid for a course project, not a
  medical diagnosis.</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
for col, v, l in [
    (k1, f"{metrics['accuracy']*100:.2f}%", "Test accuracy (154 patients)"),
    (k2, f"{metrics['cv_mean_pipeline']*100:.2f}%", "5-fold CV accuracy"),
    (k3, f"{metrics['f1_w']*100:.2f}%", "Weighted F1-score"),
    (k4, "768", "Patients in the dataset"),
]:
    col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>',
                 unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- presets
PRESETS = {
    "🔴 Patient A": dict(Pregnancies=6, Glucose=148, BloodPressure=72, SkinThickness=35,
                                  Insulin=0, BMI=33.6, DiabetesPedigreeFunction=0.627, Age=50),
    "🟢 Patient B": dict(Pregnancies=1, Glucose=85, BloodPressure=66, SkinThickness=29,
                                 Insulin=0, BMI=26.6, DiabetesPedigreeFunction=0.351, Age=31),
    "🟠 Patient C": dict(Pregnancies=0, Glucose=137, BloodPressure=40, SkinThickness=35,
                                  Insulin=168, BMI=43.1, DiabetesPedigreeFunction=2.288, Age=33),
}
DEFAULT = dict(Pregnancies=3, Glucose=117, BloodPressure=72, SkinThickness=23,
               Insulin=30, BMI=32.0, DiabetesPedigreeFunction=0.37, Age=29)

for key, val in DEFAULT.items():
    st.session_state.setdefault(key, val)


def apply_preset(values):
    for key, val in values.items():
        st.session_state[key] = val
    st.session_state.pop("last_result", None)


tab_pred, tab_model, tab_data, tab_about = st.tabs(
    ["🔮 Predict", "📊 Model & results", "🔍 Data insights", "👥 About the project"])

# ================================================================ PREDICT
with tab_pred:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.subheader("Patient measurements")
        st.caption("Quick fill with a real patient from the dataset, or enter your own values:")
        pc = st.columns(len(PRESETS) + 1)
        for col, (name, vals) in zip(pc, PRESETS.items()):
            col.button(name, on_click=apply_preset, args=(vals,), use_container_width=True)
        pc[-1].button("↺ Reset", on_click=apply_preset, args=(DEFAULT,), use_container_width=True)

        with st.container(border=True):
            a, b = st.columns(2)
            with a:
                st.slider("🩸 Glucose (mg/dL)", 0, 200, key="Glucose",
                          help="Plasma glucose concentration, 2-hour oral glucose tolerance test.")
                st.slider("⚖️ BMI (kg/m²)", 0.0, 70.0, step=0.1, key="BMI",
                          help="Body mass index = weight (kg) / height (m)².")
                st.slider("🎂 Age (years)", 21, 81, key="Age")
                st.number_input("🤰 Pregnancies", 0, 17, step=1, key="Pregnancies",
                                help="Number of times pregnant.")
            with b:
                st.slider("💓 Blood pressure (mm Hg)", 0, 122, key="BloodPressure",
                          help="Diastolic blood pressure.")
                st.slider("📏 Skin thickness (mm)", 0, 99, key="SkinThickness",
                          help="Triceps skin fold thickness.")
                st.slider("💉 Insulin (μU/mL)", 0, 846, key="Insulin",
                          help="2-hour serum insulin.")
                st.number_input("🧬 Diabetes pedigree function", 0.078, 2.42, step=0.01,
                                format="%.3f", key="DiabetesPedigreeFunction",
                                help="Score of diabetes likelihood based on family history.")
            st.caption("ℹ️ A value of **0** for Glucose, Blood pressure, Skin thickness, Insulin or BMI "
                       "means *unknown*: the model treats it as missing and fills it with the training "
                       "median, exactly as in our preprocessing.")

        predict = st.button("🔮  Predict", type="primary", use_container_width=True)

    inputs = {f: st.session_state[f] for f in FEATURES}

    if predict:
        X = pd.DataFrame([inputs])
        proba = float(model.predict_proba(X)[0, 1])
        pred = int(model.predict(X)[0])
        st.session_state["last_result"] = dict(pred=pred, proba=proba, inputs=inputs)

    with right:
        st.subheader("Prediction")
        res = st.session_state.get("last_result")
        if res is None:
            st.markdown('<div class="placeholder"><div style="font-size:2.6rem">🩺</div>'
                        '<b>Enter the measurements and press Predict.</b><br>'
                        'The result will appear here.</div>', unsafe_allow_html=True)
        else:
            p = res["proba"]
            if res["pred"] == 1:
                st.markdown(f'<div class="result pos"><div class="lbl">Model output: class 1</div>'
                            f'<div class="big">Prediction: Diabetes</div>'
                            f'<div class="sub">Estimated probability of diabetes: <b>{p*100:.1f}%</b></div></div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result neg"><div class="lbl">Model output: class 0</div>'
                            f'<div class="big">Prediction: No diabetes</div>'
                            f'<div class="sub">Estimated probability of diabetes: <b>{p*100:.1f}%</b></div></div>',
                            unsafe_allow_html=True)

            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%", "font": {"size": 40, "color": TEAL_DARK}},
                title={"text": "Probability of diabetes", "font": {"size": 15}},
                gauge={"axis": {"range": [0, 100], "ticksuffix": "%"},
                       "bar": {"color": RED if res["pred"] else GREEN, "thickness": .28},
                       "steps": [{"range": [0, 50], "color": "#DDEFE6"},
                                 {"range": [50, 100], "color": "#F6DCD5"}],
                       "threshold": {"line": {"color": TEAL_DARK, "width": 3},
                                     "thickness": .8, "value": 50}}))
            gauge.update_layout(height=250, margin=dict(l=25, r=25, t=50, b=10),
                                paper_bgcolor="rgba(0,0,0,0)", font_family="JUZ40, sans-serif")
            st.plotly_chart(gauge, use_container_width=True)
            st.caption("Decision threshold = 50%: above it the model predicts *Diabetes*.")

            # Contribution of each feature to this prediction (coef × scaled value)
            pipe = model
            Xi = pd.DataFrame([res["inputs"]])
            z = pipe.named_steps["scale"].transform(
                pipe.named_steps["impute"].transform(pipe.named_steps["clean"].transform(Xi)))[0]
            names = FEATURES + ["pregnancies_per_Age"]
            contrib = pd.Series(pipe.named_steps["clf"].coef_[0] * z, index=names).sort_values()
            with st.expander("🔎 Why this prediction? (feature contributions)", expanded=True):
                fig = go.Figure(go.Bar(
                    x=contrib.values, y=contrib.index, orientation="h",
                    marker_color=[RED if v > 0 else GREEN for v in contrib.values]))
                fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis_title="← lowers risk   ·   raises risk →",
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_family="JUZ40, sans-serif")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Each bar = model coefficient × standardised input value. "
                           "Red bars push towards *Diabetes*, green bars towards *No diabetes*.")

# ================================================================ MODEL
with tab_model:
    st.subheader("Which model, and how good is it?")
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        comp = pd.DataFrame({
            "Model": ["Logistic Regression ⭐ (deployed)", "KNN", "Decision Tree"],
            "Accuracy": [0.759740, 0.681818, 0.727273],
            "Precision": [0.755907, 0.695312, 0.732203],
            "Recall": [0.759740, 0.681818, 0.727273],
            "F1-score": [0.756979, 0.686275, 0.729246],
            "CV mean": [0.770385, 0.745942, 0.669346],
            "CV std": [0.025683, 0.032164, 0.031486],
        })
        st.dataframe(comp.style.format({c: "{:.4f}" for c in comp.columns[1:]})
                     .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score", "CV mean"],
                                    color="#FBE3D6"),
                     hide_index=True, use_container_width=True)
        st.caption("Test set = 154 patients (20%, random_state=42). Precision/Recall/F1 are weighted. "
                   "CV = 5-fold accuracy on the training set with a scaling pipeline.")

        fig = go.Figure()
        fig.add_bar(name="Test accuracy", x=["Logistic Regression", "KNN", "Decision Tree"],
                    y=[76.0, 68.2, 72.7], marker_color=TEAL, text=[76.0, 68.2, 72.7])
        fig.add_bar(name="5-fold CV accuracy", x=["Logistic Regression", "KNN", "Decision Tree"],
                    y=[77.0, 74.6, 66.9], marker_color=ORANGE, text=[77.0, 74.6, 66.9])
        fig.update_layout(barmode="group", height=330, yaxis_title="Accuracy (%)", yaxis_range=[0, 100],
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        cm = np.array(metrics["confusion_matrix"])
        fig = go.Figure(go.Heatmap(
            z=cm, x=["No diabetes", "Diabetes"], y=["No diabetes", "Diabetes"],
            text=cm, texttemplate="<b>%{text}</b>", textfont={"size": 26},
            colorscale=[[0, "#DCEBF0"], [1, TEAL]], showscale=False))
        fig.update_layout(title="Confusion matrix — Logistic Regression", height=360,
                          xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed",
                          margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"""
<div class="card"><h4>In plain language</h4><p>Of <b>154</b> test patients, <b>117</b> were classified
correctly. Of <b>55</b> patients with diabetes, the model found <b>34</b> and missed <b>21</b>
(recall ≈ {metrics['recall_diabetes']*100:.0f}%). There were <b>16</b> false alarms among 99 healthy patients.</p></div>
""", unsafe_allow_html=True)

    st.markdown("#### Why Logistic Regression?")
    w1, w2, w3 = st.columns(3)
    w1.markdown('<div class="card"><h4>Best performance</h4><p>Highest test accuracy (75.97%), '
                'F1 (75.70%) and CV accuracy (77.04%) among the three models.</p></div>',
                unsafe_allow_html=True)
    w2.markdown('<div class="card"><h4>Most stable</h4><p>Lowest CV standard deviation (0.026): '
                'consistent results across different data splits.</p></div>', unsafe_allow_html=True)
    w3.markdown('<div class="card"><h4>Simple & explainable</h4><p>A linear decision boundary captures '
                'the main relationships; each feature has an interpretable coefficient.</p></div>',
                unsafe_allow_html=True)

    st.markdown("#### What the model learned (coefficients on standardised features)")
    coefs = pd.Series(metrics["coefficients"]).sort_values()
    fig = go.Figure(go.Bar(x=coefs.values, y=coefs.index, orientation="h",
                           marker_color=[ORANGE if v > 0 else TEAL for v in coefs.values],
                           text=[f"{v:+.2f}" for v in coefs.values], textposition="outside"))
    fig.update_layout(height=360, margin=dict(l=10, r=40, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_family="JUZ40, sans-serif")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Glucose has the largest positive weight, then BMI and Age — consistent with our hypothesis "
               "that glucose is a stronger predictor than BMI.")

    s1, s2 = st.columns(2)
    s1.markdown('<div class="card"><h4>✅ What the model does well</h4><p>It is reliable at recognising '
                'patients <b>without</b> diabetes (83 of 99 correct, 84% recall for class 0) and gives a '
                'transparent, stable result.</p></div>', unsafe_allow_html=True)
    s2.markdown('<div class="card"><h4>⚠️ One limitation</h4><p>It misses about <b>38%</b> of diabetes '
                'cases (21 of 55). Insulin is missing in 374 of 768 rows (48.7%), and median imputation '
                'may hide real differences between patients.</p></div>', unsafe_allow_html=True)

# ================================================================ DATA
with tab_data:
    st.subheader("What our data looks like")
    d1, d2, d3, d4 = st.columns(4)
    for col, v, l in [(d1, "768", "Rows (no rows dropped)"),
                      (d2, "8 + 1", "Original + engineered feature"),
                      (d3, "374 / 48.7%", "Missing insulin values"),
                      (d4, "65.1% / 34.9%", "No diabetes / diabetes (500 / 268)")]:
        col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>',
                     unsafe_allow_html=True)
    st.write("")

    dfp = df.copy()
    dfp["Class"] = dfp["Outcome"].map({0: "No diabetes", 1: "Diabetes"})
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig = go.Figure()
        for cls, color in [("No diabetes", TEAL), ("Diabetes", ORANGE)]:
            fig.add_box(y=dfp.loc[dfp.Class == cls, "Glucose"], name=cls, marker_color=color,
                        boxmean=False)
        fig.update_layout(title="Glucose by outcome", height=360, showlegend=False,
                          yaxis_title="Glucose (mg/dL)", margin=dict(l=10, r=10, t=50, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Median glucose ≈ 140 for diabetic patients vs ≈ 110 without diabetes. "
                   "The boxes overlap, so glucose alone cannot separate every case.")
    with g2:
        corr = df.corr()["Outcome"].drop("Outcome").sort_values()
        fig = go.Figure(go.Bar(x=corr.values, y=corr.index, orientation="h",
                               marker_color=[ORANGE if c == corr.max() else TEAL for c in corr.values],
                               text=[f"{c:.2f}" for c in corr.values], textposition="outside"))
        fig.update_layout(title="Correlation with Outcome", height=360, xaxis_range=[0, .55],
                          margin=dict(l=10, r=30, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Glucose has the strongest correlation with Outcome (r = 0.47); BMI is weaker (r = 0.29).")

    g3, g4 = st.columns(2, gap="large")
    with g3:
        fig = go.Figure()
        for cls, color in [("No diabetes", TEAL), ("Diabetes", ORANGE)]:
            sub = dfp[(dfp.Class == cls) & (dfp.Glucose > 0) & (dfp.BMI > 0)]
            fig.add_scatter(x=sub.Glucose, y=sub.BMI, mode="markers", name=cls,
                            marker=dict(color=color, size=7, opacity=.65))
        fig.update_layout(title="Glucose vs BMI (zeros removed)", height=360, xaxis_title="Glucose",
                          yaxis_title="BMI", legend=dict(orientation="h", y=1.1),
                          margin=dict(l=10, r=10, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)
    with g4:
        miss = pd.Series({c: int((df[c] == 0).sum()) for c in
                          ["Insulin", "SkinThickness", "BloodPressure", "BMI", "Glucose"]})
        fig = go.Figure(go.Bar(x=miss.index, y=miss.values, marker_color=TEAL,
                               text=miss.values, textposition="outside"))
        fig.update_layout(title="Invalid zeros → treated as missing", height=360,
                          yaxis_title="Rows", margin=dict(l=10, r=10, t=50, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_family="JUZ40, sans-serif")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Preprocessing decisions")
    st.dataframe(pd.DataFrame({
        "Decision": ["Missing values", "Encoding", "Scaling", "Outliers", "New feature", "Split"],
        "What we did": ["Zeros → NaN; fill with train median", "None", "StandardScaler",
                        "Retained all rows", "pregnancies_per_Age = Pregnancies / Age",
                        "80/20, random_state=42 (614 / 154)"],
        "Why": ["Zeros are not physiologically valid; 374 missing insulin values — keep samples",
                "All features are numeric", "KNN uses distances; features have different scales",
                "768 rows retained; no removal experiment", "Pregnancies and Age correlate (r = 0.54)",
                "Medians and scaler fitted on training data only → no data leakage"],
    }), hide_index=True, use_container_width=True)
    with st.expander("Show the raw dataset (768 rows)"):
        st.dataframe(df, use_container_width=True, height=300)

# ================================================================ ABOUT
with tab_about:
    st.subheader("Can we predict diabetes from patient measurements?")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("""
<div class="card"><h4>The problem</h4><p>Binary classification on the <b>Pima Indians Diabetes Database</b>
(UCI / Kaggle): 768 female patients aged 21+, 8 medical features, target <b>Outcome</b>
(0 = no diabetes, 1 = diabetes). Patient measurements may help identify people who need further
diabetes screening — it is not a diagnostic tool.</p></div>
<div class="card"><h4>Our hypothesis (Week 1)</h4><p>Patients with higher glucose and BMI values are more
likely to have diabetes, and glucose will be a stronger predictor than BMI.</p></div>
<div class="card"><h4>Verdict: partly supported</h4><p>Glucose (r = 0.47) and BMI (r = 0.29) both correlate
positively with Outcome, and glucose also has the largest model coefficient.</p></div>
""", unsafe_allow_html=True)
    with a2:
        st.markdown("""
<div class="card"><h4>How the app works</h4><p>
1. Your inputs are put into a one-row table with the 8 original features.<br>
2. The saved <b>scikit-learn Pipeline</b> (<code>model.joblib</code>) is loaded once and cached — it is
<b>never retrained</b> in the app.<br>
3. The pipeline replaces invalid zeros with NaN, adds <i>pregnancies_per_Age</i>, fills missing values with the
training medians, standardises, and applies Logistic Regression.<br>
4. The app shows the class (0/1) and the predicted probability.</p></div>
<div class="card"><h4>Next improvement</h4><p>Compare median imputation with a missingness-aware approach in a
5-fold pipeline, evaluating diabetes-class recall and F1 on the same holdout split.</p></div>
""", unsafe_allow_html=True)

    st.markdown("#### Team 56")
    st.dataframe(pd.DataFrame({
        "Member": ["Salim Tokhtobayev", "Ернар Әбдіжәлелұлы", "Әміре Әбдіқадыр"],
        "Student ID": ["24B070520", "24B032169", "23B031527"],
        "Role": ["Modeling lead", "EDA lead", "Report & presentation lead"],
        "Contribution": ["Compared three classifiers with 5-fold CV; fixed scaling leakage with a pipeline",
                         "Plots, invalid-zero detection, train-median imputation",
                         "Organised results around the hypothesis; explained performance and limitations"],
    }), hide_index=True, use_container_width=True)

st.markdown('<div class="foot">Team 56 · Introduction to Machine Learning · Final exam app · '
            'Logistic Regression · scikit-learn 1.9.1 · For educational use only — not medical advice.</div>',
            unsafe_allow_html=True)
