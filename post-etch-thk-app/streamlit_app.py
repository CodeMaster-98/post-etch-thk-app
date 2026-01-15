import os
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model.pkl"

model = joblib.load(MODEL_FILE)


# =============================
# Page config
# =============================
st.set_page_config(page_title="Post-Etch Thickness Predictor", layout="centered")

MODEL_FILE = "model.pkl"
META_FILE = "model_meta.json"  # optional


# =============================
# Load model
# =============================
if not os.path.exists(MODEL_FILE):
    st.error(f"❌ {MODEL_FILE} not found. Put {MODEL_FILE} in the same folder as streamlit_app.py")
    st.stop()

model = joblib.load(MODEL_FILE)

# Defaults & constants
INC_TARGET = 720.0
POST_TARGET = 60.0
TIME_TOL = 0.5  # sec

# Model expects features even if you remove from UI
DEFAULT_Q_ER_CV = 0.012958      # paste your training median here
DEFAULT_DAYS_SINCE_QUAL = 0.0   # if you don't track it in app

# Qual ER conversion from delta qual thickness
QER_DIVISOR = 30.0  # Q_ER_mean = DeltaQual / 30


# =============================
# Limits requested
# =============================
# Delta Qual Thk (chamber performance)
QUAL_TARGET = 540
QUAL_UCL = 555
QUAL_LCL = 525
QUAL_USL = 565
QUAL_LSL = 515

# Incoming thickness
INC_TGT = 720
INC_UCL = 754
INC_LCL = 686
INC_USL = 800
INC_LSL = 640

# Post thickness
POST_TGT = 60
POST_UCL = 85
POST_LCL = 35
POST_USL = 90
POST_LSL = 30


# =============================
# Feature lists (from meta if available)
# =============================
model_num_features = ["Inc Thk", "Etch Time", "Q_ER_mean", "Q_ER_CV"]
model_cat_features = ["Chamber"]

if os.path.exists(META_FILE):
    try:
        with open(META_FILE, "r") as f:
            meta = json.load(f)
        model_num_features = meta.get("features_num", model_num_features)
        model_cat_features = meta.get("features_cat", model_cat_features)
        INC_TARGET = float(meta.get("INC_TARGET", INC_TARGET))
        POST_TARGET = float(meta.get("POST_TARGET", POST_TARGET))
        TIME_TOL = float(meta.get("TIME_TOL_SEC", TIME_TOL))
    except Exception:
        pass

ALL_FEATURES = model_num_features + model_cat_features


# =============================
# Session history
# =============================
if "history" not in st.session_state:
    st.session_state["history"] = pd.DataFrame(columns=[
        "timestamp",
        "Inc Thk",
        "Delta_Qual_Thk",
        "Q_ER_mean",
        "Chamber",
        "Pred_Post_Thk",
        "Ideal_Post",
        "Prod_ER",
        "New_Time",
        "Time_Delta",
        "Action"
    ])


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def warn_if_outside_ucl_lcl(value, LCL, UCL, label):
    if value < LCL or value > UCL:
        st.warning(f"⚠️ {label} = {value:.2f} is OUTSIDE control limits (LCL={LCL}, UCL={UCL})")
    else:
        st.success(f"✅ {label} = {value:.2f} is within control limits (LCL={LCL}, UCL={UCL})")


def plot_trend_chart(df, y_col, title, target, UCL, LCL, USL, LSL, y_label):
    """Sequence/time trend chart."""
    if df.empty:
        st.info("No history yet. Click Predict to start collecting datapoints.")
        return

    x = np.arange(1, len(df) + 1)
    y = df[y_col].astype(float).values

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(x, y, marker="o", linewidth=1.8)

    ax.axhline(target, color="green", linestyle=":", linewidth=2, label=f"Target={target}")
    ax.axhline(UCL, color="blue", linestyle="-", linewidth=2, label=f"UCL={UCL}")
    ax.axhline(LCL, color="blue", linestyle="-", linewidth=2, label=f"LCL={LCL}")
    ax.axhline(USL, color="red", linestyle="-", linewidth=2, label=f"USL={USL}")
    ax.axhline(LSL, color="red", linestyle="-", linewidth=2, label=f"LSL={LSL}")

    ax.scatter([x[-1]], [y[-1]], s=90)  # highlight latest

    ax.set_title(title)
    ax.set_xlabel("Sequence (latest on the right)")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    st.pyplot(fig)


def plot_qual_sequence_with_chamber_labels(df, target, UCL, LCL, USL, LSL):
    """
    QUAL chart:
    - X axis = sequence (like incoming trend)
    - Each point has its chamber label as the x tick text (CH1/CH3/CH4)
    """
    if df.empty:
        st.info("No history yet. Click Predict to start collecting datapoints.")
        return

    df_plot = df.sort_values("timestamp").reset_index(drop=True)

    x = np.arange(1, len(df_plot) + 1)
    y = df_plot["Delta_Qual_Thk"].astype(float).values
    chamber_labels = df_plot["Chamber"].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(x, y, marker="o", linewidth=1.8)

    # lines (your spec)
    ax.axhline(target, color="green", linestyle=":", linewidth=2, label=f"Target={target}")
    ax.axhline(UCL, color="blue", linestyle="-", linewidth=2, label=f"UCL={UCL}")
    ax.axhline(LCL, color="blue", linestyle="-", linewidth=2, label=f"LCL={LCL}")
    ax.axhline(USL, color="red", linestyle="-", linewidth=2, label=f"USL={USL}")
    ax.axhline(LSL, color="red", linestyle="-", linewidth=2, label=f"LSL={LSL}")

    # ✅ X-axis like incoming, but label each event with chamber
    ax.set_xticks(x)
    ax.set_xticklabels(chamber_labels, rotation=70)

    ax.set_title("Chamber Performance Status (Delta Qual Thk) — Sequence view")
    ax.set_xlabel("Chamber per event (left → right = older → latest)")
    ax.set_ylabel("Delta Qual Thk (Å)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    st.pyplot(fig)


# =============================
# Styling for Prediction Result (matches your design)
# =============================
st.markdown("""
<style>
.pred-card {
    background: #2f5aa0;
    padding: 26px 18px;
    border-radius: 18px;
    text-align: center;
    color: white;
    width: 60%;
    margin: 10px auto 18px auto;
    box-shadow: 0 6px 18px rgba(0,0,0,0.35);
}
.pred-title {
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 12px;
}
.pred-value {
    font-size: 56px;
    font-weight: 800;
    line-height: 1;
}
.metric-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 10px;
    padding: 14px 10px;
    text-align: center;
}
.metric-label {
    font-size: 14px;
    font-weight: 700;
    opacity: 0.9;
}
.metric-value {
    font-size: 26px;
    font-weight: 800;
    margin-top: 6px;
}
.action-banner {
    padding: 14px 14px;
    border-radius: 8px;
    font-weight: 800;
    text-align: left;
    margin-top: 16px;
    border: 1px solid rgba(255,255,255,0.18);
}
.action-green { background: rgba(0, 128, 0, 0.28); color: #c9ffd1; }
.action-red   { background: rgba(160, 0, 0, 0.28); color: #ffd1d1; }
.action-grey  { background: rgba(90, 90, 90, 0.28); color: #e6e6e6; }
</style>
""", unsafe_allow_html=True)


# =============================
# UI
# =============================
st.title("Post-Etch Thickness Predictor (XGBoost)")
st.caption("Fixed-time etch decision support + SPC/Spec status charts")

with st.sidebar:
    st.header("Chart Options")
    show_inc_chart = st.checkbox("Show Incoming Thickness chart (trend)", value=True)
    show_qual_chart = st.checkbox("Show QUAL chart (by Chamber)", value=True)
    show_post_chart = st.checkbox("Show Post Thickness chart (trend)", value=True)
    show_history_table = st.checkbox("Show history table", value=False)

    if st.button("Clear history"):
        st.session_state["history"] = st.session_state["history"].iloc[0:0]
        st.success("History cleared.")


st.subheader("Inputs")

inc_thk = st.number_input("Incoming Thickness (Å)", value=720.0, step=0.1)
etch_time = st.number_input("Etch Time (sec)", value=50.0, step=0.1)

delta_qual = st.number_input("Delta Qual Etch Thickness (Å)", value=540.0, step=1.0)

# Convert DeltaQual -> Q_ER_mean
q_er_mean = float(delta_qual) / QER_DIVISOR
st.write(f"Computed Qual Etch Rate Mean (Å/s) = **{q_er_mean:.4f}**  (DeltaQual / 30)")

chamber = st.selectbox("Chamber", ["CH1", "CH3", "CH4"])
#days_since_qual = st.number_input("Days Since Last Qual (optional)", value=float(DEFAULT_DAYS_SINCE_QUAL), step=1.0)

if st.button("Predict"):
    # Build row for model; include extra features if model expects them
    row = {
        "Inc Thk": float(inc_thk),
        "Etch Time": float(etch_time),
        "Q_ER_mean": float(q_er_mean),
        "Q_ER_CV": float(DEFAULT_Q_ER_CV),
        "Chamber": str(chamber),

        # if model expects these, we supply them
        "Q_DelThk_mean": float(delta_qual),
        "days_since_qual": float(DEFAULT_DAYS_SINCE_QUAL),
    }

    for c in ALL_FEATURES:
        if c not in row:
            row[c] = 0.0 if c in model_num_features else str(chamber)

    X_one = pd.DataFrame([row])[ALL_FEATURES]

    # Predict
    pred_post = float(model.predict(X_one)[0])

    # Logic calculations
    ideal_post = POST_TARGET + (float(inc_thk) - INC_TARGET)

    prod_er = (float(inc_thk) - pred_post) / float(etch_time) if float(etch_time) > 0 else np.nan
    need_remove = float(inc_thk) - ideal_post

    new_time = (need_remove / prod_er) if (not np.isnan(prod_er) and prod_er > 0) else np.nan
    time_delta = float(etch_time) - new_time if not np.isnan(new_time) else np.nan

    if np.isnan(time_delta):
        action = "Review (Invalid)"
    elif abs(time_delta) <= TIME_TOL:
        action = "Maintain Time"
    elif time_delta > TIME_TOL:
        action = "Need Reduce Time"
    else:
        action = "Need Increase Time"

    # Save to history
    new_row = {
        "timestamp": _now(),
        "Inc Thk": float(inc_thk),
        "Delta_Qual_Thk": float(delta_qual),
        "Q_ER_mean": float(q_er_mean),
        "Chamber": str(chamber),
        "Pred_Post_Thk": float(pred_post),
        "Ideal_Post": float(ideal_post),
        "Prod_ER": float(prod_er) if not np.isnan(prod_er) else np.nan,
        "New_Time": float(new_time) if not np.isnan(new_time) else np.nan,
        "Time_Delta": float(time_delta) if not np.isnan(time_delta) else np.nan,
        "Action": action
    }
    st.session_state["history"] = pd.concat([st.session_state["history"], pd.DataFrame([new_row])], ignore_index=True)

    hist = st.session_state["history"].copy()

# ----------------------------
    # Charts section (optional)
    # ----------------------------
    st.subheader("SPC Chart")

    # Incoming status + trend chart
    if show_inc_chart:
        warn_if_outside_ucl_lcl(float(inc_thk), LCL=INC_LCL, UCL=INC_UCL, label="Incoming Thk (Å)")
        plot_trend_chart(
            df=hist,
            y_col="Inc Thk",
            title="Incoming Thickness Status (Trend)",
            target=INC_TGT, UCL=INC_UCL, LCL=INC_LCL, USL=INC_USL, LSL=INC_LSL,
            y_label="Incoming Thk (Å)"
        )

    # Qual status + chamber chart
    if show_qual_chart:
        warn_if_outside_ucl_lcl(float(delta_qual), LCL=525, UCL=555, label="Delta Qual Thk (Å)")
        plot_qual_sequence_with_chamber_labels(
           df=hist,
           target=540, UCL=555, LCL=525, USL=565, LSL=515
    )






    # ----------------------------
    # Prediction result 
    # ----------------------------

    prod_er_txt = f"{prod_er:.3f}" if not np.isnan(prod_er) else "N/A"
    new_time_txt = f"{new_time:.2f}" if not np.isnan(new_time) else "N/A"
    time_delta_txt = f"{time_delta:.2f}" if not np.isnan(time_delta) else "N/A"

    # banner color
    if action == "Maintain Time":
        banner_class = "action-green"
    elif action in ["Need Increase Time", "Need Reduce Time"]:
        banner_class = "action-red"
    else:
        banner_class = "action-grey"

    st.subheader("\nPrediction Result")

  # Post status + trend chart (predicted)
    if show_post_chart:
        warn_if_outside_ucl_lcl(float(pred_post), LCL=POST_LCL, UCL=POST_UCL, label="Predicted Post Thk (Å)")
        plot_trend_chart(
            df=hist,
            y_col="Pred_Post_Thk",
            title="Post-Etch Thickness Status (Predicted Trend)",
            target=POST_TGT, UCL=POST_UCL, LCL=POST_LCL, USL=POST_USL, LSL=POST_LSL,
            y_label="Post Thk (Å)"
        )


    st.markdown(f"""
    <div class="pred-card">
      <div class="pred-title">Predicted Post-Etch Thickness (Å)</div>
      <div class="pred-value">{pred_post:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-box">
          <div class="metric-label">Ideal Post Thickness <br/>(Å)</div>
          <div class="metric-value">{ideal_post:.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-box">
          <div class="metric-label">Estimated Prod ER<br/>(Å/s)</div>
          <div class="metric-value">{prod_er_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-box">
          <div class="metric-label">New Time Suggested<br/>(sec)</div>
          <div class="metric-value">{new_time_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-box">
          <div class="metric-label">Time Delta<br/>(sec)</div>
          <div class="metric-value">{time_delta_txt}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="action-banner {banner_class}">
      Action: {action}
    </div>
    """, unsafe_allow_html=True)

    

    # Optional history table
    if show_history_table:
        st.subheader("Collected Datapoints (Session)")
        st.dataframe(hist.tail(200))
else:
    st.info("Enter inputs and click **Predict** to generate prediction, action, and charts.")

