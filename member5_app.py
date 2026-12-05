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
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE = Path(__file__).parent
MODEL_DIR, FIG_DIR, DATA_DIR = BASE / "models", BASE / "figures", BASE / "data"
BLUE, ORANGE = "#257de0", "#f47230"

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
            actions.append("📄 Offer a discounted **1- or 2-year contract** (contract type is the strongest churn driver).")
        elif feat in ("tenure", "TenureGroup") and row["tenure"] <= 12:
            actions.append("🤝 New customer: schedule a **welcome / onboarding call** and a first-year loyalty reward.")
        elif feat in ("OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection") and row[feat] == "No":
            actions.append(f"🛡️ Offer **{FRIENDLY[feat]} free for 3 months** (customers with support add-ons churn about half as often).")
        elif feat == "InternetService" and row["InternetService"] == "Fiber optic":
            actions.append("📶 Fiber customer: run a **service-quality check** and review the fiber price plan.")
        elif feat == "PaymentMethod" and row["PaymentMethod"] == "Electronic check":
            actions.append("💳 Give a small bill credit for switching to **automatic payment** (bank transfer / card).")
        elif feat in ("MonthlyCharges", "AvgMonthlySpend") and row["MonthlyCharges"] >= 70:
            actions.append("💲 High bill: review the plan and offer a **cheaper bundle** with the same services.")
        elif feat == "PaperlessBilling" and row["PaperlessBilling"] == "Yes":
            actions.append("✉️ Send a clear monthly **usage & savings summary** to increase perceived value.")
    seen, unique = set(), []
    for a in actions:
        if a not in seen:
            seen.add(a); unique.append(a)
    return unique[:4] or ["✅ No urgent action needed — keep normal service and loyalty communication."]


def top_reason(contrib: pd.Series) -> str:
    f = contrib.idxmax()
    return FRIENDLY.get(f, f) if contrib.max() > 0 else "—"


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="ChurnGuard – Telecom Retention Advisor", page_icon="📡", layout="wide")
st.title("📡 ChurnGuard — Telecom Customer Churn Prediction & Retention Advisor")
st.caption("CSE431 Machine Learning · Group 10 · Decision-support tool for the customer retention team")

with st.sidebar:
    st.header("Model")
    st.write(f"**{META['model_name']}** (tuned)")
    m = META["test_metrics_at_threshold"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    c2.metric("Recall", f"{m['Recall']:.3f}")
    c1.metric("F1", f"{m['F1']:.3f}")
    c2.metric("Precision", f"{m['Precision']:.3f}")
    st.caption(f"Decision threshold: {THRESHOLD} · evaluated on {META['test_rows']:,} unseen customers")
    st.divider()
    st.markdown("**Risk levels**\n\n"
                f"- Very high: P ≥ 0.70\n- High: P ≥ {THRESHOLD} (flagged)\n"
                "- Medium: 0.25 ≤ P < threshold\n- Low: P < 0.25")

tab1, tab2, tab3 = st.tabs(["👤 Single customer", "📋 Batch scoring (CSV)", "📊 Model insights"])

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
    st.selectbox("Quick-fill a demo profile", ["Custom", *EXAMPLES], key="example", on_change=load_example)
    with st.form("customer"):
        a, b, c = st.columns(3)
        with a:
            st.subheader("Account")
            st.slider("Tenure (months with company)", 0, 72, key="tenure")
            st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract")
            st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                            "Bank transfer (automatic)", "Credit card (automatic)"], key="PaymentMethod")
            st.radio("Paperless billing", ["Yes", "No"], horizontal=True, key="PaperlessBilling")
            st.number_input("Monthly charges ($)", 18.0, 120.0, step=0.5, key="MonthlyCharges")
            st.number_input("Total charges so far ($)", 0.0, 9000.0, step=10.0, key="TotalCharges",
                            help="Usually ≈ tenure × monthly charges")
        with b:
            st.subheader("Services")
            st.radio("Phone service", ["Yes", "No"], horizontal=True, key="PhoneService")
            st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], key="MultipleLines")
            st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="InternetService")
            opts = ["No", "Yes", "No internet service"]
            for s in ADDONS:
                st.selectbox(FRIENDLY[s], opts, key=s)
        with c:
            st.subheader("Customer")
            st.radio("Gender", ["Female", "Male"], horizontal=True, key="gender")
            st.radio("Senior citizen (65+)", ["No", "Yes"], horizontal=True, key="SeniorCitizen")
            st.radio("Partner", ["Yes", "No"], horizontal=True, key="Partner")
            st.radio("Dependents", ["Yes", "No"], horizontal=True, key="Dependents")
        submitted = st.form_submit_button("🔍 Predict churn risk", type="primary", width="stretch")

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

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Churn probability", f"{p * 100:.1f}%")
        k2.metric("Risk level", level)
        k3.metric("Decision", "Contact now" if p >= THRESHOLD else "No action")
        k4.metric("Revenue at risk (12 mo.)", f"${rec['MonthlyCharges'] * 12 * p:,.0f}",
                  help="monthly charge × 12 × churn probability")
        (st.error if p >= THRESHOLD else st.success)(
            f"**{level} risk.** " + ("This customer is likely to leave — the retention team should contact them."
                                     if p >= THRESHOLD else "This customer is likely to stay."))

        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Why? (SHAP explanation)")
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
            chart_df = pd.DataFrame({"Feature": [FRIENDLY.get(f, f) for f in top.index],
                                     "Value": [str(X_one.iloc[0][f]) for f in top.index],
                                     "SHAP": top.values,
                                     "Effect": ["Increases risk" if v > 0 else "Decreases risk" for v in top.values]})
            chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("SHAP:Q", title="Contribution to churn score (log-odds)"),
                y=alt.Y("Feature:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.3),
                        axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                color=alt.Color("Effect:N", scale=alt.Scale(domain=["Increases risk", "Decreases risk"],
                                                            range=[ORANGE, BLUE]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Feature", "Value", alt.Tooltip("SHAP:Q", format="+.3f"), "Effect"],
            )
            st.altair_chart(chart, width="stretch", height=380)
            st.caption("Orange bars push the prediction towards churn, blue bars towards staying.")
        with right:
            st.subheader("Recommended retention actions")
            for act in recommendations(X_one.iloc[0], contrib):
                st.markdown(f"- {act}")

# ---------------------------------------------------------------- Tab 2: batch scoring
with tab2:
    st.write("Upload a CSV with the same columns as the company's customer table "
             "(`customerID` optional, `Churn` not needed). The app ranks customers by churn risk "
             "and creates a call list for the retention team.")
    up = st.file_uploader("Customer CSV", type="csv")
    use_sample = st.button("Use sample file (25 customers)")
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
                         "Churn probability", min_value=0.0, max_value=1.0, format="%.2f")})
        st.download_button("⬇️ Download call list (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "churn_call_list.csv", "text/csv")

        order = ["Low", "Medium", "High", "Very high"]
        counts = out["Risk level"].value_counts().reindex(order, fill_value=0).reset_index()
        counts.columns = ["Risk level", "Customers"]
        bar = alt.Chart(counts).mark_bar(cornerRadiusEnd=4, color=ORANGE, size=40).encode(
            x=alt.X("Risk level:N", sort=order), y="Customers:Q",
            tooltip=["Risk level", "Customers"]).properties(height=250, title="Customers by risk level")
        st.altair_chart(bar, width="stretch")

# ---------------------------------------------------------------- Tab 3: model insights
with tab3:
    st.subheader(f"Final model: tuned {META['model_name']}")
    st.json(META["best_params"], expanded=False)
    m = META["test_metrics_at_threshold"]
    cols = st.columns(5)
    for col, (k, v) in zip(cols, m.items()):
        col.metric(k, f"{v:.3f}")
    st.caption("Metrics on the 20% hold-out test set (customers never seen during training or tuning).")
    figs = [("m4_shap_bar.png", "Global feature importance (SHAP)"),
            ("m4_shap_beeswarm.png", "How each feature pushes predictions"),
            ("m4_tuning_before_after.png", "Effect of hyper-parameter tuning"),
            ("m4_final_evaluation.png", "Confusion matrix, ROC and precision–recall curves")]
    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2)
        for col, (f, cap) in zip((c1, c2), figs[i:i + 2]):
            if (FIG_DIR / f).exists():
                col.image(str(FIG_DIR / f), caption=cap, width="stretch")
