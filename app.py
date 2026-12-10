# app.py: Work Order Insights
# Predicts the repair cost (regression) and the risk of missing the SLA (classification)
# for maintenance work orders. Data: 1,500 synthetic orders (rules are in the notebook).
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Work Order Insights", page_icon="🛠️", layout="wide")

CAT_COLS = ["department", "category", "priority", "weekday"]
NUM_COLS = ["asset_age_years", "tech_experience_years", "parts_needed", "estimated_hours", "open_backlog"]
FEATURES = CAT_COLS + NUM_COLS          # only what is known when an order is opened (no leakage)
SLA_DAYS = {"High": 3, "Medium": 5, "Low": 10}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ])


@st.cache_data
def load_data():
    return pd.read_csv("work_orders_ml.csv")


@st.cache_resource
def train_models():
    """Train once when the app starts (same split as the notebook, so the same results)."""
    df = load_data()
    X = df[FEATURES]
    X_train, X_test, yc_train, yc_test, yl_train, yl_test = train_test_split(
        X, df["cost_rs"], df["late"], test_size=0.2, random_state=42, stratify=df["late"])

    cost_model = Pipeline([("pre", preprocessor()), ("model", LinearRegression())]).fit(X_train, yc_train)
    late_model = Pipeline([("pre", preprocessor()), ("model", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1))]).fit(X_train, yl_train)

    cost_pred = cost_model.predict(X_test)
    late_pred = late_model.predict(X_test)
    metrics = {
        "cost_mae": mean_absolute_error(yc_test, cost_pred),
        "cost_mae_baseline": mean_absolute_error(yc_test, np.full(len(yc_test), yc_train.mean())),
        "cost_r2": r2_score(yc_test, cost_pred),
        "late_accuracy": accuracy_score(yl_test, late_pred),
        "late_precision": precision_score(yl_test, late_pred),
        "late_recall": recall_score(yl_test, late_pred),
        "late_f1": f1_score(yl_test, late_pred),
        "late_rate": df["late"].mean(),
    }
    test = {"X": X_test, "cost": yc_test, "cost_pred": cost_pred, "late": yl_test}
    return cost_model, late_model, metrics, test


df = load_data()
cost_model, late_model, m, test = train_models()

st.title("🛠️ Work Order Insights")
st.caption("Predicts the repair cost and the risk of missing the SLA for a new maintenance order. "
           "Built with scikit-learn on 1,500 synthetic work orders (rules documented in the notebook).")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Alarm level (late-risk threshold)", 0.2, 0.8, 0.5, 0.05,
                          help="Lower = catch more late orders, but more false alarms.")
    st.markdown("**Model quality (test set)**")
    st.write(f"Cost: average error **Rs {m['cost_mae']:,.0f}** "
             f"(baseline Rs {m['cost_mae_baseline']:,.0f}), R² **{m['cost_r2']:.2f}**")
    st.write(f"Late risk: F1 **{m['late_f1']:.2f}**, recall **{m['late_recall']:.2f}**")

tab_predict, tab_results, tab_data = st.tabs(["Predict", "How good is it?", "Data"])

# ---------- Predict ----------
with tab_predict:
    with st.form("order"):
        c1, c2, c3 = st.columns(3)
        department = c1.selectbox("Department", sorted(df["department"].unique()))
        category = c2.selectbox("Category", sorted(df["category"].unique()))
        priority = c3.selectbox("Priority", ["High", "Medium", "Low"])
        weekday = c1.selectbox("Opened on", WEEKDAYS)
        asset_age = c2.slider("Machine age (years)", 0, 15, 5)
        tech_exp = c3.slider("Technician experience (years)", 0, 10, 3)
        est_hours = c1.number_input("Estimated work (hours)", min_value=0.5, max_value=40.0, value=4.0, step=0.5)
        backlog = c2.slider("Orders already in the queue", 0, 29, 10)
        parts = c3.checkbox("Needs spare parts")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        order = pd.DataFrame([{
            "department": department, "category": category, "priority": priority, "weekday": weekday,
            "asset_age_years": asset_age, "tech_experience_years": tech_exp, "parts_needed": int(parts),
            "estimated_hours": est_hours, "open_backlog": backlog,
        }])
        cost = float(cost_model.predict(order[FEATURES])[0])
        risk = float(late_model.predict_proba(order[FEATURES])[0, 1])

        k1, k2, k3 = st.columns(3)
        k1.metric("Predicted cost", f"Rs {round(cost, -2):,.0f}", help=f"Usually within ± Rs {m['cost_mae']:,.0f}")
        k2.metric("Risk of missing the SLA", f"{risk:.0%}")
        k3.metric("SLA for this priority", f"{SLA_DAYS[priority]} days")
        if risk >= threshold:
            st.error("⚠️ Likely to be late. Consider a more experienced technician, ordering parts early, "
                     "or moving it up the queue.")
        else:
            st.success("✅ Likely to close within the SLA.")

# ---------- How good is it? ----------
with tab_results:
    a, b, c, d = st.columns(4)
    a.metric("Cost error (MAE)", f"Rs {m['cost_mae']:,.0f}",
             f"-{1 - m['cost_mae'] / m['cost_mae_baseline']:.0%} vs baseline", delta_color="inverse")
    b.metric("Cost R²", f"{m['cost_r2']:.2f}")
    c.metric("Late-risk F1", f"{m['late_f1']:.2f}")
    d.metric("Late orders caught (recall)", f"{m['late_recall']:.0%}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(test["cost"], test["cost_pred"], s=10, alpha=0.5)
        lims = [test["cost"].min(), test["cost"].max()]
        ax.plot(lims, lims, "r--", label="perfect prediction")
        ax.set_xlabel("Actual cost (Rs)")
        ax.set_ylabel("Predicted cost (Rs)")
        ax.set_title("Cost model: actual vs predicted")
        ax.legend()
        st.pyplot(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_estimator(late_model, test["X"], test["late"], display_labels=["on time", "late"],
                                              cmap="Blues", ax=ax, colorbar=False)
        ax.set_title("Late-risk model: confusion matrix")
        st.pyplot(fig)

    st.markdown(f"""
**Why these models?**
- **Cost → Linear Regression.** The cost rule is additive (category + hours + parts + machine age),
  so a straight line fits best. A Random Forest was not better.
- **Lateness → Random Forest.** Being late depends on thresholds and combinations
  (priority × workload, new technicians, weekends), which trees learn well.
- **No leakage.** Only information known when the order is opened is used, never the final cost or closing time.
- **Accuracy is not enough.** {1 - m['late_rate']:.0%} of orders are on time, so a model that always says
  "on time" scores {1 - m['late_rate']:.0%} accuracy while catching zero late orders. That is why F1 and recall are shown.
""")

# ---------- Data ----------
with tab_data:
    st.write("Averages by priority")
    st.dataframe(df.groupby("priority")[["cost_rs", "days_to_close", "late"]].mean().round(2)
                   .reindex(["High", "Medium", "Low"]))
    st.write("First 20 orders")
    st.dataframe(df.head(20))
    st.download_button("Download the dataset (CSV)", df.to_csv(index=False), "work_orders_ml.csv", "text/csv")

st.divider()
st.caption("Synthetic data (documented rules + random noise) · Python, pandas, scikit-learn, Streamlit · Shoaib Hassan")
