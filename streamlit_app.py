import os
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# -- Config -------------------------------------------------------------------
RESULTS_FILE = "data/stream_results.csv"

# credentials stored in env vars to avoid committing them to git
# before running, set:
#   export FRAUDGUARD_SENDER= "something@gmail.com"
#   export FRAUDGUARD_PASSWORD= " app-password"  <- Gmail App Password, not real password
#   export FRAUDGUARD_RECEIVER ="supervisor@example.com"
SENDER_EMAIL   = os.getenv("FRAUDGUARD_SENDER",   "")
SENDER_PASS    = os.getenv("FRAUDGUARD_PASSWORD",  "")  # empty = email alerts off
RECEIVER_EMAIL = os.getenv("FRAUDGUARD_RECEIVER",  "")

st.set_page_config(page_title="FraudGuard Dashboard", layout="wide")
st.title("FraudGuard  Real Time Transaction Fraud Detection")


# -- Email alert --------------------------------------------------------------
def send_alert_email(tx_id: int, prob: float, risk: str) -> bool:
    """
    Sends a Gmail alert when a transaction is flagged as MEDIUM or HIGH risk.
    Returns True if the email was sent successfully, False otherwise.
    SMTP_SSL on port 465 is used here — it establishes SSL from the start
    so there's no STARTTLS handshake to worry about.
    """
    # if any credential is missing, skip rather than crash
    if not all([SENDER_EMAIL, SENDER_PASS, RECEIVER_EMAIL]):
        return False

    subject = f"[FraudGuard] {risk} Risk Alert — Transaction {tx_id}"
    body = f"""
FraudGuard has flagged a transaction that requires attention.

Transaction ID   : {tx_id}
Fraud Probability: {prob:.4f}
Risk Level       : {risk}

Please review this transaction in the FraudGuard dashboard.
"""

    # build the email message
    msg = MIMEMultipart()
    msg["From"]    = SENDER_EMAIL
    msg["To"]      = RECEIVER_EMAIL
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        # connect to Gmail's SMTP server and send
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(SENDER_EMAIL, SENDER_PASS)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        return True
    except Exception as e:
        # show the error in the sidebar but don't stop the dashboard
        st.sidebar.warning(f"Email failed: {e}")
        return False


def maybe_send_alerts(df: pd.DataFrame, threshold: float):
    """
    Goes through all flagged transactions and sends an email for any
    that haven't been alerted yet. Uses session state to track which
    tx_ids have already been sent so we don't repeat on every refresh.
    """
    # initialise the set on first run
    if "alerted_tx_ids" not in st.session_state:
        st.session_state.alerted_tx_ids = set()

    # only look at transactions above the current threshold
    flagged = df[df["fraud_probability"] >= threshold].copy()
    if flagged.empty:
        return

    for _, row in flagged.iterrows():
        tx_id = int(row["tx_id"])

        # already sent an alert for this one, skip it
        if tx_id in st.session_state.alerted_tx_ids:
            continue

        risk = str(row.get("risk", "MEDIUM")).upper()

        # LOW risk is below threshold by definition so no need to alert
        if risk in ("MEDIUM", "HIGH"):
            sent = send_alert_email(tx_id, float(row["fraud_probability"]), risk)
            # mark as alerted regardless of whether the email sent
            # so we don't keep retrying on every refresh
            st.session_state.alerted_tx_ids.add(tx_id)

            if sent:
                st.toast(f"Alert email sent — tx={tx_id} ({risk})")


# -- Data loading -------------------------------------------------------------
def load_results() -> pd.DataFrame | None:
    # return None if the file doesn't exist yet — streamer may not have started
    if not os.path.exists(RESULTS_FILE):
        return None
    try:
        df = pd.read_csv(RESULTS_FILE)
        # also return None if file exists but is empty
        return df if not df.empty else None
    except Exception:
        # streamer may be mid-write, next refresh will pick it up
        return None


# -- Metrics ------------------------------------------------------------------
def compute_metrics(df: pd.DataFrame, threshold: float) -> dict | None:
    """
    Calculates precision, recall, F1, and confusion matrix values
    using the live threshold from the sidebar slider.
    The CSV stores raw probabilities so we can re-threshold here at any time
    without needing to re-run the streamer.
    """
    # can't compute metrics without ground truth labels
    if "true_label" not in df.columns:
        return None

    y_true = df["true_label"].astype(int)
    # apply the current threshold to get binary predictions
    y_pred = (df["fraud_probability"] >= threshold).astype(int)

    # confusion matrix values
    tp = int(((y_true == 1) & (y_pred == 1)).sum())  # correctly flagged fraud
    fp = int(((y_true == 0) & (y_pred == 1)).sum())  # legitimate flagged as fraud
    tn = int(((y_true == 0) & (y_pred == 0)).sum())  # correctly cleared
    fn = int(((y_true == 1) & (y_pred == 0)).sum())  # fraud we missed

    # avoid division by zero if all predictions are one class
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


# colour-codes the risk column in the transaction table
def style_risk(val: str) -> str:
    colours = {"HIGH": "#ff4b4b", "MEDIUM": "#ffa500", "LOW": "#21c354"}
    colour = colours.get(str(val).upper(), "")
    return f"color: {colour}; font-weight: bold;" if colour else ""


# -- Sidebar ------------------------------------------------------------------
st.sidebar.header("Dashboard Controls")
# how often the page auto-refreshes to pull new streamer data
refresh_sec  = st.sidebar.slider("Refresh rate (seconds)", 1, 10, 2)
# limit how many rows are shown in charts and tables
show_last_n  = st.sidebar.slider("Show last N transactions", 20, 1000, 200)
# toggle to hide non-alert rows in the transaction table
alert_filter = st.sidebar.checkbox("Show alerts only in transaction table", value=False)

st.sidebar.markdown("---")

# -- Threshold slider ---------------------------------------------------------
# this is the main control — changing it instantly updates alerts, metrics,
# and charts without touching the streamer process at all.
# set to 0.3 by default because fraud detection favours high recall —
# it's better to over-flag and investigate than to miss real fraud
st.sidebar.markdown("### Decision Threshold")
threshold = st.sidebar.slider(
    "Fraud probability threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.30,
    step=0.05,
    help="Transactions above this probability are flagged as alerts. "
         "Lower = catch more fraud but more false alarms. "
         "Higher = fewer alerts but more missed frauds.",
)

# give the user a quick heads-up about the tradeoff at the current value
if threshold < 0.3:
    st.sidebar.info("Low threshold — high recall, expect more false alarms")
elif threshold > 0.6:
    st.sidebar.warning("High threshold — fewer alerts but may miss real fraud")
else:
    st.sidebar.success("Balanced threshold")

st.sidebar.markdown("---")

# -- Email config status ------------------------------------------------------
st.sidebar.markdown("### Email Alerts")
# show a status indicator so it's obvious at a glance whether alerts are working
if all([SENDER_EMAIL, SENDER_PASS, RECEIVER_EMAIL]):
    st.sidebar.success(f"Enabled -> {RECEIVER_EMAIL}")
else:
    st.sidebar.error(
        "Not configured. Set env vars:\n"
        "`FRAUDGUARD_SENDER`\n"
        "`FRAUDGUARD_PASSWORD`\n"
        "`FRAUDGUARD_RECEIVER`"
    )

st.sidebar.markdown("---")
# reminder of what each risk level means relative to the threshold
st.sidebar.markdown("**Risk Levels**")
st.sidebar.markdown("HIGH   - prob >= 0.80")
st.sidebar.markdown("MEDIUM — prob >= threshold")
st.sidebar.markdown("LOW    — prob < threshold")

# triggers a page rerender every N seconds to pick up new streamer data
st_autorefresh(interval=refresh_sec * 1000, key="fraudguard_refresh")


# -- Main dashboard -----------------------------------------------------------
df = load_results()

# nothing to show yet — tell the user how to start the streamer
if df is None:
    st.info("No stream results yet. Run the streamer to populate data/stream_results.csv")
    st.code(
        "python -m src.fraudguard.stream "
        "--data data/creditcard.csv "
        "--model models/eval/hist_gbt.joblib "
        "--speed 5 --limit 500 --threshold 0.30 "
        "--sample random --out data/stream_results.csv"
    )
    st.stop()

# re-derive alert and risk columns using the live slider value
# the CSV threshold is fixed from when the streamer ran, this overrides it
df["alert"] = (df["fraud_probability"] >= threshold).astype(int)
df["risk"]  = df["fraud_probability"].apply(
    lambda p: "HIGH" if p >= max(0.8, threshold) else ("MEDIUM" if p >= threshold else "LOW")
)

# check for new flagged transactions and send emails if needed
maybe_send_alerts(df, threshold)

# -- KPI row ------------------------------------------------------------------
# summary stats shown at the top so the most important numbers are visible first
total     = len(df)
alerts    = int(df["alert"].sum())
max_prob  = float(df["fraud_probability"].max())
avg_prob  = float(df["fraud_probability"].mean())
alert_pct = (alerts / total * 100) if total else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Transactions Processed", f"{total:,}")
c2.metric("Alerts Triggered",       f"{alerts:,}", delta=f"{alert_pct:.1f}% alert rate")
c3.metric("Max Fraud Probability",  f"{max_prob:.4f}")
c4.metric("Avg Fraud Probability",  f"{avg_prob:.4f}")
c5.metric("Threshold (live)",       f"{threshold:.2f}")

# -- Live model performance ---------------------------------------------------
# score only rows the model never trained on when the streamer marked them —
# including training rows would make the metrics look better than they are
has_split = "split" in df.columns
metrics = compute_metrics(df[df["split"] == "test"] if has_split else df, threshold)
if metrics:
    st.markdown("---")
    st.subheader("Live Model Performance")
    if has_split:
        st.caption("Measured only on held-out test transactions the model never trained on.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision",          f"{metrics['precision']:.4f}",
              help="Of all flagged transactions, what fraction were real fraud?")
    m2.metric("Recall",             f"{metrics['recall']:.4f}",
              help="Of all real frauds, what fraction did we catch?")
    m3.metric("F1 Score",           f"{metrics['f1']:.4f}")
    # FN is the most important number in fraud detection — these are the ones we missed
    m4.metric("Missed Frauds (FN)", metrics['fn'],
              help="Real frauds the model didn't flag at this threshold")
    st.caption(
        f"TP={metrics['tp']} | FP={metrics['fp']} | TN={metrics['tn']} | FN={metrics['fn']}"
    )

    # confusion matrix — shows at a glance where the model is going wrong
    # high FP = too many false alarms, high FN = missing too much real fraud
    cm_data = pd.DataFrame(
        [[metrics["tn"], metrics["fp"]],
         [metrics["fn"], metrics["tp"]]],
        index=["Actual Legit", "Actual Fraud"],
        columns=["Predicted Legit", "Predicted Fraud"],
    )
    st.markdown("**Confusion Matrix**")
    st.dataframe(cm_data.style.format("{:,}"), use_container_width=False)

# -- Risk distribution --------------------------------------------------------
if "risk" in df.columns:
    st.markdown("---")
    st.subheader("Risk Distribution")
    # reindex to ensure HIGH/MEDIUM/LOW always appear in the same order
    risk_counts = df["risk"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0)
    st.bar_chart(risk_counts)

# -- Fraud probability chart --------------------------------------------------
st.markdown("---")
st.subheader(f"Fraud Probability  Last {show_last_n} Transactions")
# reset index so the x-axis shows position, not the original row number
chart_df = df[["fraud_probability"]].tail(show_last_n).reset_index(drop=True)
st.line_chart(chart_df)

# -- Transaction table --------------------------------------------------------
st.markdown("---")
st.subheader("Latest Transactions")
# sort descending so the most recent transactions appear at the top
latest = df.tail(show_last_n).sort_values("tx_id", ascending=False)
if alert_filter:
    # filter down to alerts only if the checkbox is ticked
    latest = latest[latest["alert"] == 1]

if "risk" in latest.columns:
    st.dataframe(latest.style.map(style_risk, subset=["risk"]), use_container_width=True)
else:
    st.dataframe(latest, use_container_width=True)

# -- Top alerts ---------------------------------------------------------------
st.markdown("---")
st.subheader("Top 50 Alerts (Highest Fraud Probability)")
# sort by probability descending so the most suspicious transactions are at the top
top_alerts = (
    df[df["alert"] == 1]
    .sort_values("fraud_probability", ascending=False)
    .head(50)
)
if top_alerts.empty:
    st.success("No alerts at the current threshold.")
else:
    if "risk" in top_alerts.columns:
        st.dataframe(top_alerts.style.map(style_risk, subset=["risk"]),
                     use_container_width=True)
    else:
        st.dataframe(top_alerts, use_container_width=True)