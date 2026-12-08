"""
Member 5 — Application & Integration
Project : ChurnGuard: Telecom Customer Churn Prediction and Retention Advisor
Course  : CSE431 Machine Learning · Fall 2026 · Group 10
Member 5: Md. Shams Tibriz Khan Turza — 232-15-423

Streamlit web application used by a telecom retention team.
  * Tab 1 – Single customer: enter details -> churn probability, risk level,
            SHAP reasons and recommended retention actions.
  * Tab 2 – Batch scoring: upload a CSV of customers -> ranked call list (downloadable).
  * Tab 3 – Model insights: final model, metrics and explainability charts.

Run:   streamlit run member5_app.py
Needs: models/churn_model.joblib, models/shap_background.joblib, models/model_metadata.json
       (created by member4_tuning_evaluation.ipynb)
"""
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE = Path(__file__).parent
MODEL_DIR, FIG_DIR, DATA_DIR = BASE / "models", BASE / "figures", BASE / "data"
BLUE, ORANGE, NAVY = "#257de0", "#f47230", "#13315C"
RISK_COLORS = {"Low": BLUE, "Medium": "#8A94A6", "High": ORANGE, "Very high": "#C2410C"}

# --------------------------------------------------------------------------------------
# Same feature engineering as Members 2-4 (must match training exactly)
# --------------------------------------------------------------------------------------
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
RAW_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["NumAddOnServices"] = (X[ADDONS] == "Yes").sum(axis=1)
    X["AvgMonthlySpend"] = np.where(X["tenure"] > 0,
                                    X["TotalCharges"] / X["tenure"].clip(lower=1),
                                    X["MonthlyCharges"])
    X["TenureGroup"] = pd.cut(X["tenure"], bins=[-1, 12, 24, 48, 72],
                              labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    X["HasFamily"] = ((X["Partner"] == "Yes") | (X["Dependents"] == "Yes")).astype(int)
    X["IsAutoPay"] = X["PaymentMethod"].str.contains("automatic").astype(int)
    return X


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare an uploaded/entered table exactly like the training data."""
    df = df.copy()
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).clip(0, 72)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    return add_features(df[RAW_COLS])


# --------------------------------------------------------------------------------------
# Load model artefacts (cached so they load only once)
# --------------------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "churn_model.joblib")
    background = joblib.load(MODEL_DIR / "shap_background.joblib")
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    explainer = shap.TreeExplainer(clf, background)
    feat_names = list(prep.get_feature_names_out())
    # map every one-hot / numeric model feature back to its original business column
    orig = {}
    for f in feat_names:
        if f.startswith("num__"):
            orig[f] = f[5:]
        else:
            orig[f] = next(c for c in meta["cat_cols"] if f.startswith(f"cat__{c}_"))
    return model, prep, explainer, feat_names, orig, meta


model, prep, explainer, FEAT_NAMES, ORIG, META = load_artifacts()
THRESHOLD = META["threshold"]

FRIENDLY = {
    "Contract": "Contract type", "tenure": "Tenure (months)", "TenureGroup": "Tenure group",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "TechSupport": "Tech support", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "PaymentMethod": "Payment method",
    "PaperlessBilling": "Paperless billing", "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges", "AvgMonthlySpend": "Average monthly spend",
    "NumAddOnServices": "Number of add-on services", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "MultipleLines": "Multiple lines",
    "PhoneService": "Phone service", "SeniorCitizen": "Senior citizen", "Partner": "Partner",
    "Dependents": "Dependents", "HasFamily": "Has family", "IsAutoPay": "Automatic payment",
    "gender": "Gender",
}


def risk_level(p: float) -> str:
    if p >= 0.70:
        return "Very high"
    if p >= THRESHOLD:
        return "High"
    if p >= 0.25:
        return "Medium"
    return "Low"


def explain(X_fe: pd.DataFrame) -> pd.DataFrame:
    """SHAP values summed per original business feature (rows = customers)."""
    Xt = pd.DataFrame(prep.transform(X_fe), columns=FEAT_NAMES)
    sv = explainer(Xt).values
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    per_feat = pd.DataFrame(sv, columns=FEAT_NAMES)
    return per_feat.T.groupby(pd.Series(ORIG)).sum().T   # sum one-hot columns




def recommendations(row: pd.Series, contrib: pd.Series) -> list[str]:
    """Rule-based retention actions, triggered only by features that INCREASE risk."""
    up = contrib[contrib > 0].sort_values(ascending=False)
    actions = []
    for feat in up.index:
        if feat == "Contract" and row["Contract"] == "Month-to-month":
            actions.append("Offer a discounted **1- or 2-year contract** (contract type is the strongest churn driver).")
        elif feat in ("tenure", "TenureGroup") and row["tenure"] <= 12:
            actions.append("New customer: schedule a **welcome / onboarding call** and a first-year loyalty reward.")
        elif feat in ("OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection") and row[feat] == "No":
            actions.append(f"Offer **{FRIENDLY[feat]} free for 3 months** (customers with support add-ons churn about half as often).")
        elif feat == "InternetService" and row["InternetService"] == "Fiber optic":
            actions.append("Fiber customer: run a **service-quality check** and review the fiber price plan.")
        elif feat == "PaymentMethod" and row["PaymentMethod"] == "Electronic check":
            actions.append("Give a small bill credit for switching to **automatic payment** (bank transfer / card).")
        elif feat in ("MonthlyCharges", "AvgMonthlySpend") and row["MonthlyCharges"] >= 70:
            actions.append("High bill: review the plan and offer a **cheaper bundle** with the same services.")
        elif feat == "PaperlessBilling" and row["PaperlessBilling"] == "Yes":
            actions.append("Send a clear monthly **usage & savings summary** to increase perceived value.")
    seen, unique = set(), []
    for a in actions:
        if a not in seen:
            seen.add(a); unique.append(a)
    return unique[:4] or ["No urgent action needed: keep normal service and loyalty communication."]


def top_reason(contrib: pd.Series) -> str:
    f = contrib.idxmax()
    return FRIENDLY.get(f, f) if contrib.max() > 0 else "—"


def md_bold(text: str) -> str:
    """**bold** -> <b>bold</b> for use inside HTML blocks."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# --------------------------------------------------------------------------------------
# Page setup and styling
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="ChurnGuard · Customer Churn Prediction", page_icon="📡", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1280px; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  #MainMenu, footer {{ visibility: hidden; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}

  .hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1D4E89 100%); color: #fff;
           border-radius: 16px; padding: 28px 32px; margin-bottom: 1.2rem; }}
  .hero h1 {{ color: #fff; font-size: 2.1rem; font-weight: 700; margin: 0 0 6px 0; padding: 0; }}
  .hero p {{ color: #D6E2F3; font-size: 1.05rem; margin: 0 0 16px 0; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .chip {{ background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
           border-radius: 999px; padding: 5px 14px; font-size: 0.88rem; color: #fff; }}
  .chip b {{ color: #fff; }}

  .section-label {{ font-size: 0.78rem; font-weight: 700; color: #5B6B82; text-transform: uppercase;
                    letter-spacing: 0.06em; margin: 0 0 0.4rem 0; }}

  .result {{ border: 1px solid #E3E8EF; border-radius: 14px; padding: 22px 24px; background: #fff;
             box-shadow: 0 1px 3px rgba(16,24,40,0.06); margin: 0.6rem 0 1rem 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .kpi .lbl {{ font-size: 0.82rem; color: #5B6B82; margin-bottom: 4px; }}
  .kpi .val {{ font-size: 1.9rem; font-weight: 700; color: #1B2333; line-height: 1.15; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; color: #fff;
            font-weight: 600; font-size: 1.05rem; margin-top: 4px; }}
  .gauge {{ position: relative; height: 12px; background: #EDF1F6; border-radius: 999px; margin: 20px 0 6px 0; }}
  .gauge .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }}
  .gauge .mark {{ position: absolute; top: -5px; width: 2px; height: 22px; background: #1B2333; }}
  .gauge-lbl {{ display: flex; justify-content: space-between; font-size: 0.78rem; color: #5B6B82; }}
  .verdict {{ margin-top: 14px; padding: 10px 14px; border-radius: 10px; font-size: 0.97rem; }}

  .action {{ border: 1px solid #E3E8EF; border-left: 4px solid {ORANGE}; border-radius: 10px;
             padding: 12px 14px; margin-bottom: 10px; background: #FCFDFE; font-size: 0.96rem; }}
  .action.ok {{ border-left-color: {BLUE}; }}
  .action .n {{ display: inline-block; min-width: 22px; height: 22px; border-radius: 50%; background: {NAVY};
                color: #fff; text-align: center; font-size: 0.78rem; line-height: 22px; margin-right: 8px; }}

  .foot {{ color: #8A94A6; font-size: 0.8rem; text-align: center; margin-top: 2.5rem;
           border-top: 1px solid #E3E8EF; padding-top: 14px; }}
  div[data-testid="stMetric"] {{ background: #F7F9FC; border: 1px solid #E3E8EF; border-radius: 12px; padding: 12px 16px; }}
</style>
""", unsafe_allow_html=True)

m_test = META["test_metrics_at_threshold"]
st.markdown(f"""
<div class="hero">
  <h1>ChurnGuard</h1>
  <p>Predict which customers are likely to leave, understand why, and act before they do.</p>
  <div class="chips">
    <span class="chip">Model: <b>tuned {META['model_name']}</b></span>
    <span class="chip">ROC-AUC <b>{m_test['ROC-AUC']:.3f}</b></span>
    <span class="chip">Catches <b>{m_test['Recall'] * 100:.0f}%</b> of churners</span>
    <span class="chip">Tested on <b>{META['test_rows']:,}</b> unseen customers</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch scoring", "Model insights"])

# ---------------------------------------------------------------- Tab 1: single customer
EXAMPLES = {
    "High-risk example": dict(gender="Female", SeniorCitizen="Yes", Partner="No", Dependents="No",
                              tenure=2, PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
                              OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
                              StreamingTV="Yes", StreamingMovies="No", Contract="Month-to-month",
                              PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=89.9),
    "Loyal example": dict(gender="Male", SeniorCitizen="No", Partner="Yes", Dependents="Yes",
                          tenure=60, PhoneService="Yes", MultipleLines="Yes", InternetService="DSL",
                          OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes",
                          StreamingTV="No", StreamingMovies="No", Contract="Two year",
                          PaperlessBilling="No", PaymentMethod="Bank transfer (automatic)", MonthlyCharges=65.5),
}
DEFAULTS = EXAMPLES["High-risk example"]


def load_example():
    ex = EXAMPLES.get(st.session_state["example"])
    if ex:
        for k, v in ex.items():
            st.session_state[k] = v
        st.session_state["TotalCharges"] = round(ex["tenure"] * ex["MonthlyCharges"], 2)


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("TotalCharges", round(DEFAULTS["tenure"] * DEFAULTS["MonthlyCharges"], 2))

with tab1:
    top_l, top_r = st.columns([2, 1], vertical_alignment="bottom")
    with top_l:
        st.markdown("#### Customer profile")
        st.caption("Enter the customer's account, service and personal details, or load an example profile.")
    with top_r:
        st.selectbox("Load an example profile", ["Custom", *EXAMPLES], key="example", on_change=load_example)

    with st.form("customer", border=False):
        a, b, c = st.columns(3, gap="medium")
        with a, st.container(border=True):
            st.markdown('<p class="section-label">Account & billing</p>', unsafe_allow_html=True)
            st.slider("Tenure (months with company)", 0, 72, key="tenure")
            st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract")
            st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                            "Bank transfer (automatic)", "Credit card (automatic)"], key="PaymentMethod")
            st.radio("Paperless billing", ["Yes", "No"], horizontal=True, key="PaperlessBilling")
            st.number_input("Monthly charges ($)", 18.0, 120.0, step=0.5, key="MonthlyCharges")
            st.number_input("Total charges so far ($)", 0.0, 9000.0, step=10.0, key="TotalCharges",
                            help="Usually ≈ tenure × monthly charges")
        with b, st.container(border=True):
            st.markdown('<p class="section-label">Services</p>', unsafe_allow_html=True)
            st.radio("Phone service", ["Yes", "No"], horizontal=True, key="PhoneService")
            st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], key="MultipleLines")
            st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="InternetService")
            opts = ["No", "Yes", "No internet service"]
            for s in ADDONS:
                st.selectbox(FRIENDLY[s], opts, key=s)
        with c, st.container(border=True):
            st.markdown('<p class="section-label">Customer</p>', unsafe_allow_html=True)
            st.radio("Gender", ["Female", "Male"], horizontal=True, key="gender")
            st.radio("Senior citizen (65+)", ["No", "Yes"], horizontal=True, key="SeniorCitizen")
            st.radio("Partner", ["Yes", "No"], horizontal=True, key="Partner")
            st.radio("Dependents", ["Yes", "No"], horizontal=True, key="Dependents")
        submitted = st.form_submit_button("Predict churn risk", type="primary", width="stretch")

    if submitted:
        ss = st.session_state
        rec = {k: ss[k] for k in RAW_COLS}
        rec["SeniorCitizen"] = 1 if ss["SeniorCitizen"] == "Yes" else 0
        # keep inputs consistent: no internet -> internet add-ons must be "No internet service"
        if rec["InternetService"] == "No":
            for s in ADDONS:
                rec[s] = "No internet service"
        if rec["PhoneService"] == "No":
            rec["MultipleLines"] = "No phone service"
        X_one = clean_raw(pd.DataFrame([rec]))
        p = float(model.predict_proba(X_one)[0, 1])
        contrib = explain(X_one).iloc[0]
        level = risk_level(p)
        color = RISK_COLORS[level]
        contact = p >= THRESHOLD
        verdict_bg, verdict_fg = ("#FDECE3", "#9A3412") if contact else ("#E8F1FC", "#1D4E89")
        verdict = ("This customer is likely to leave. The retention team should contact them."
                   if contact else "This customer is likely to stay. No retention action is needed now.")

        st.markdown(f"""
<div class="result">
  <div class="kpis">
    <div class="kpi"><div class="lbl">Churn probability</div><div class="val">{p * 100:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Risk level</div><span class="badge" style="background:{color}">{level}</span></div>
    <div class="kpi"><div class="lbl">Decision</div><div class="val">{"Contact now" if contact else "No action"}</div></div>
    <div class="kpi"><div class="lbl">Revenue at risk (12 months)</div><div class="val">${rec['MonthlyCharges'] * 12 * p:,.0f}</div></div>
  </div>
  <div class="gauge">
    <div class="fill" style="width:{p * 100:.1f}%; background:{color}"></div>
    <div class="mark" style="left:{THRESHOLD * 100:.1f}%"></div>
  </div>
  <div class="gauge-lbl"><span>0%</span><span>Contact threshold {THRESHOLD * 100:.1f}%</span><span>100%</span></div>
  <div class="verdict" style="background:{verdict_bg}; color:{verdict_fg}"><b>{level} risk.</b> {verdict}</div>
</div>
""", unsafe_allow_html=True)

        left, right = st.columns([1.15, 1], gap="large")
        with left:
            st.markdown("#### Why this prediction")
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
            chart_df = pd.DataFrame({"Feature": [FRIENDLY.get(f, f) for f in top.index],
                                     "Value": [str(X_one.iloc[0][f]) for f in top.index],
                                     "SHAP": top.values,
                                     "Effect": ["Increases risk" if v > 0 else "Decreases risk" for v in top.values]})
            chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("SHAP:Q", title="Contribution to churn score (log-odds)", axis=alt.Axis(tickCount=6)),
                y=alt.Y("Feature:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.3),
                        axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                color=alt.Color("Effect:N", scale=alt.Scale(domain=["Increases risk", "Decreases risk"],
                                                            range=[ORANGE, BLUE]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Feature", "Value", alt.Tooltip("SHAP:Q", format="+.3f"), "Effect"],
            ).configure_view(strokeWidth=0).configure_axis(grid=True, gridColor="#EDF1F6", domain=False)
            st.altair_chart(chart, width="stretch", height=360)
            st.caption("SHAP values: orange bars push the prediction towards churn, blue bars towards staying.")
        with right:
            st.markdown("#### Recommended retention actions")
            acts = recommendations(X_one.iloc[0], contrib)
            ok = acts[0].startswith("No urgent action")
            html = "".join(f'<div class="action{" ok" if ok else ""}"><span class="n">{i}</span>{md_bold(act)}</div>'
                           for i, act in enumerate(acts, 1))
            st.markdown(html, unsafe_allow_html=True)
            st.caption("Actions are suggested only for the factors that increase this customer's risk.")

# ---------------------------------------------------------------- Tab 2: batch scoring
with tab2:
    st.markdown("#### Score a customer list")
    st.caption("Upload a CSV with the same columns as the customer table (`customerID` optional, `Churn` not needed). "
               "Customers are ranked by churn risk to create a call list for the retention team.")
    u_l, u_r = st.columns([3, 1], vertical_alignment="center")
    with u_l:
        up = st.file_uploader("Customer CSV", type="csv", label_visibility="collapsed")
    with u_r:
        use_sample = st.button("Use sample file (25 customers)", width="stretch")
    df_in = None
    if up is not None:
        df_in = pd.read_csv(up)
    elif use_sample or st.session_state.get("batch_sample"):
        st.session_state["batch_sample"] = True
        df_in = pd.read_csv(DATA_DIR / "sample_customers.csv")

    if df_in is not None:
        try:
            X_b = clean_raw(df_in)
        except ValueError as e:
            st.error(str(e)); st.stop()
        probs = model.predict_proba(X_b)[:, 1]
        contribs = explain(X_b)
        out = pd.DataFrame({
            "customerID": df_in["customerID"] if "customerID" in df_in else np.arange(1, len(df_in) + 1),
            "Churn probability": probs.round(3),
            "Risk level": [risk_level(p) for p in probs],
            "Contact": np.where(probs >= THRESHOLD, "Yes", "No"),
            "Top reason": [top_reason(contribs.iloc[i]) for i in range(len(df_in))],
            "First action": [recommendations(X_b.iloc[i], contribs.iloc[i])[0].replace("**", "").split(" (")[0] for i in range(len(df_in))],
            "Monthly charges": X_b["MonthlyCharges"].values,
            "Revenue at risk (12 mo.)": (X_b["MonthlyCharges"].values * 12 * probs).round(0),
        }).sort_values("Churn probability", ascending=False).reset_index(drop=True)

        flagged = out[out["Contact"] == "Yes"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Customers scored", len(out))
        k2.metric("Flagged for contact", f"{len(flagged)} ({len(flagged) / len(out) * 100:.0f}%)")
        k3.metric("Revenue at risk (flagged, 12 mo.)", f"${flagged['Revenue at risk (12 mo.)'].sum():,.0f}")

        st.dataframe(out, width="stretch", hide_index=True,
                     column_config={"Churn probability": st.column_config.ProgressColumn(
                         "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"),
                         "Monthly charges": st.column_config.NumberColumn(format="$%.2f"),
                         "Revenue at risk (12 mo.)": st.column_config.NumberColumn(format="$%d")})
        st.download_button("Download call list (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "churn_call_list.csv", "text/csv", type="primary")

        order = ["Low", "Medium", "High", "Very high"]
        counts = out["Risk level"].value_counts().reindex(order, fill_value=0).reset_index()
        counts.columns = ["Risk level", "Customers"]
        bar = alt.Chart(counts).mark_bar(cornerRadiusEnd=4, size=48).encode(
            x=alt.X("Risk level:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Customers:Q", title="Customers"),
            color=alt.Color("Risk level:N", scale=alt.Scale(domain=order, range=[RISK_COLORS[o] for o in order]),
                            legend=None),
            tooltip=["Risk level", "Customers"]).properties(height=260, title="Customers by risk level") \
            .configure_view(strokeWidth=0).configure_axis(grid=True, gridColor="#EDF1F6", domain=False)
        st.altair_chart(bar, width="stretch")

# ---------------------------------------------------------------- Tab 3: model insights
with tab3:
    st.markdown(f"#### Final model: tuned {META['model_name']}")
    st.caption(f"Evaluated on a hold-out test set of {META['test_rows']:,} customers never seen during training or tuning. "
               f"Customers with a churn probability of at least {THRESHOLD} are flagged for contact.")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, m_test.items()):
        col.metric(k, f"{v:.3f}")

    i_l, i_r = st.columns([1, 1], gap="large")
    with i_l:
        st.markdown("##### Risk levels")
        st.dataframe(pd.DataFrame({
            "Risk level": ["Very high", "High", "Medium", "Low"],
            "Churn probability": ["≥ 0.70", f"{THRESHOLD} – 0.70", f"0.25 – {THRESHOLD}", "< 0.25"],
            "Action": ["Contact first", "Contact", "Monitor", "Normal service"]}), hide_index=True, width="stretch")
    with i_r:
        st.markdown("##### Tuned hyper-parameters")
        params = pd.DataFrame({"Parameter": list(META["best_params"]),
                               "Value": [f"{v:.3g}" if isinstance(v, float) else str(v) for v in META["best_params"].values()]})
        st.dataframe(params, hide_index=True, width="stretch")

    figs = [("m4_shap_bar.png", "Global feature importance (SHAP)"),
            ("m4_shap_beeswarm.png", "How each feature pushes predictions"),
            ("m4_tuning_before_after.png", "Effect of hyper-parameter tuning"),
            ("m4_final_evaluation.png", "Confusion matrix, ROC and precision–recall curves")]
    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2, gap="medium")
        for col, (f, cap) in zip((c1, c2), figs[i:i + 2]):
            if (FIG_DIR / f).exists():
                with col, st.container(border=True):
                    st.markdown(f"##### {cap}")
                    st.image(str(FIG_DIR / f), width="stretch")

st.markdown('<div class="foot">ChurnGuard · tuned XGBoost trained on the IBM Telco Customer Churn dataset '
            '(7,043 customers) · Predictions support, and do not replace, retention decisions.</div>',
            unsafe_allow_html=True)
