
import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "fraud_detection_model.pkl"
SPLITS_PATH = ROOT_DIR / "data" / "data_splits.pkl"
DEMO_PATH = ROOT_DIR / "dashboard" / "demo_transactions.json"

API_URL = "http://localhost:8000"
THRESHOLD = 0.24

FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


st.set_page_config(
    page_title="Fraud Detection Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_transaction" not in st.session_state:
    st.session_state.last_transaction = None


# ============================================================
# 3. THEME
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
}

.stApp p,
.stApp label,
.stApp li {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #30435f;
    padding: 17px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #aebdd0 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stNumberInput input,
.stTextInput input {
    background-color: #172338 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
}

[data-baseweb="select"] > div {
    background-color: #172338 !important;
    color: #ffffff !important;
    border-color: #475569 !important;
}

[data-testid="stExpander"] {
    background-color: #172338;
    border: 1px solid #334155;
    border-radius: 10px;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 42px;
    font-weight: 600;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #1d4ed8 !important;
}

hr {
    border-color: #334155;
}

[data-testid="stCaptionContainer"] {
    color: #94a3b8 !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD MODEL AND VALIDATION DATA
# ============================================================

@st.cache_resource
def load_model_and_splits():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"Data splits not found: {SPLITS_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    splits = joblib.load(SPLITS_PATH)

    return model, splits


@st.cache_data
def calculate_model_metrics(_model, splits):

    X_val = splits["X_val"]
    y_val = splits["y_val"]

    probabilities = _model.predict_proba(X_val)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    average_precision = average_precision_score(
        y_val,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_val,
        probabilities
    )

    report = classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        output_dict=True,
        zero_division=0
    )

    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y_val,
            probabilities
        )
    )

    fpr, tpr, _ = roc_curve(
        y_val,
        probabilities
    )

    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "report": report,
        "pr_precision": precision_curve,
        "pr_recall": recall_curve,
        "fpr": fpr,
        "tpr": tpr,
        "y_val": y_val
    }


# ============================================================
# 5. API FUNCTIONS
# ============================================================

def check_api():

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        return response.status_code == 200

    except requests.exceptions.RequestException:
        return False


def analyze_transaction(transaction):

    response = requests.post(
        f"{API_URL}/predict",
        json=transaction,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# 6. HISTORY
# ============================================================

def save_transaction(transaction, result):

    record = {
        "id": len(st.session_state.history) + 1,
        "time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "amount": transaction["Amount"],
        "probability": result["fraud_probability"],
        "prediction": result["prediction"],
        "decision": result["decision"]
    }

    st.session_state.history.insert(0, record)

    st.session_state.last_result = result

    st.session_state.last_transaction = transaction


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🛡️ Fraud Engine")

    st.caption("Machine Learning Risk Monitoring")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Model Performance",
            "Transaction Analyzer",
            "Transaction History"
        ]
    )

    st.divider()

    st.subheader("System Status")

    if check_api():
        st.success("API Online")
    else:
        st.error("API Offline")

    st.caption("Model: Tuned Random Forest")
    st.caption(f"Decision Threshold: {THRESHOLD:.0%}")
    st.caption("Backend: FastAPI")


# ============================================================
# 8. LOAD ANALYTICS
# ============================================================

try:

    model, splits = load_model_and_splits()

    metrics = calculate_model_metrics(
        model,
        splits
    )

    analytics_available = True

except Exception as error:

    analytics_available = False
    metrics = None

    st.error("Could not load model analytics.")

    st.code(str(error))


# ============================================================
# 9. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title("Fraud Detection Dashboard")

    st.caption(
        "Machine Learning transaction monitoring and risk analysis."
    )

    history = st.session_state.history

    total = len(history)

    fraud_count = sum(
        item["prediction"] == 1
        for item in history
    )

    legitimate_count = total - fraud_count

    fraud_rate = (
        fraud_count / total * 100
        if total > 0
        else 0
    )

    st.subheader("Live Session Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Transactions Analyzed", total)
    c2.metric("Fraud Detected", fraud_count)
    c3.metric("Legitimate", legitimate_count)
    c4.metric("Fraud Rate", f"{fraud_rate:.1f}%")

    st.divider()

    st.subheader("Model Performance Snapshot")

    if analytics_available:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        c2.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        c3.metric(
            "F1 Score",
            f"{metrics['f1']:.2%}"
        )

        c4.metric(
            "Average Precision",
            f"{metrics['average_precision']:.4f}"
        )

        st.caption(
            "Calculated on the validation dataset at the selected threshold."
        )

        st.divider()

        st.subheader("Confusion Matrix")

        cm = metrics["confusion_matrix"]

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Legitimate", "Actual Fraud"],
            columns=["Predicted Legitimate", "Predicted Fraud"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.caption(
            "Rows represent actual classes; columns represent model predictions."
        )

    else:

        st.warning(
            "Model analytics are unavailable until the model and validation splits are present."
        )

    st.divider()

    st.subheader("Quick Actions")

    st.write(
        "Use Transaction Analyzer to test a transaction "
        "through the prediction API."
    )


# ============================================================
# 10. MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Evaluation of the selected Random Forest model."
    )

    if not analytics_available:

        st.error(
            "Cannot calculate metrics. Check your model and data files."
        )

    else:

        st.info(
            f"Evaluation dataset: Validation | Threshold: {THRESHOLD:.0%}"
        )

        # --------------------------------------------
        # Dataset information
        # --------------------------------------------

        y_val = metrics["y_val"]

        total_rows = len(y_val)

        fraud_rows = int((y_val == 1).sum())

        legitimate_rows = int((y_val == 0).sum())

        fraud_percentage = (
            fraud_rows / total_rows * 100
        )

        st.subheader("Validation Dataset")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Transactions", f"{total_rows:,}")
        c2.metric("Legitimate Transactions", f"{legitimate_rows:,}")
        c3.metric("Fraud Transactions", f"{fraud_rows:,}")

        st.write("Class Distribution")

        distribution = pd.DataFrame(
            {
                "Transactions": [
                    legitimate_rows,
                    fraud_rows
                ]
            },
            index=[
                "Legitimate",
                "Fraud"
            ]
        )

        st.bar_chart(distribution)

        st.caption(
            f"Fraud represents {fraud_percentage:.4f}% of the validation dataset."
        )

        st.divider()

        # --------------------------------------------
        # Main metrics
        # --------------------------------------------

        st.subheader("Classification Metrics")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        c2.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        c3.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        c4.metric(
            "F1 Score",
            f"{metrics['f1']:.2%}"
        )

        c5, c6, c7, c8 = st.columns(4)

        c5.metric(
            "Specificity",
            f"{metrics['specificity']:.2%}"
        )

        c6.metric(
            "Average Precision",
            f"{metrics['average_precision']:.4f}"
        )

        c7.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.4f}"
        )

        c8.metric(
            "Threshold",
            f"{THRESHOLD:.0%}"
        )

        st.caption(
            "Average Precision summarizes the precision-recall curve; "
            "ROC-AUC measures ranking performance across thresholds."
        )

        st.divider()

        # --------------------------------------------
        # Confusion Matrix
        # --------------------------------------------

        st.subheader("Confusion Matrix")

        st.write(
            "How the model classified the validation transactions."
        )

        cm = metrics["confusion_matrix"]

        cm_df = pd.DataFrame(
            cm,
            index=[
                "Actual Legitimate",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Legitimate",
                "Predicted Fraud"
            ]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        tn = metrics["tn"]
        fp = metrics["fp"]
        fn = metrics["fn"]
        tp = metrics["tp"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("True Negatives", f"{tn:,}")
        c2.metric("False Positives", f"{fp:,}")
        c3.metric("False Negatives", f"{fn:,}")
        c4.metric("True Positives", f"{tp:,}")

        st.markdown("**Understanding the results**")

        st.write(f"- True Negatives: {tn:,} legitimate transactions correctly identified.")
        st.write(f"- False Positives: {fp:,} legitimate transactions incorrectly flagged.")
        st.write(f"- False Negatives: {fn:,} fraud transactions missed by the model.")
        st.write(f"- True Positives: {tp:,} fraud transactions correctly detected.")

        st.divider()

        # --------------------------------------------
        # Classification Report
        # --------------------------------------------

        st.subheader("Classification Report")

        report = metrics["report"]

        report_df = pd.DataFrame(
            {
                "Precision": [
                    report["Legitimate"]["precision"],
                    report["Fraud"]["precision"]
                ],
                "Recall": [
                    report["Legitimate"]["recall"],
                    report["Fraud"]["recall"]
                ],
                "F1 Score": [
                    report["Legitimate"]["f1-score"],
                    report["Fraud"]["f1-score"]
                ],
                "Support": [
                    report["Legitimate"]["support"],
                    report["Fraud"]["support"]
                ]
            },
            index=[
                "Legitimate",
                "Fraud"
            ]
        )

        st.dataframe(
            report_df.style.format({
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}",
                "Support": "{:.0f}"
            }),
            use_container_width=True
        )

        st.divider()

        # --------------------------------------------
        # Precision Recall Curve
        # --------------------------------------------

        st.subheader("Precision-Recall Curve")

        pr_df = pd.DataFrame({
            "Recall": metrics["pr_recall"],
            "Precision": metrics["pr_precision"]
        })

        st.line_chart(
            pr_df,
            x="Recall",
            y="Precision"
        )

        st.metric(
            "Average Precision",
            f"{metrics['average_precision']:.4f}"
        )

        st.caption(
            "Shows the trade-off between precision and recall across probability thresholds."
        )

        st.divider()

        # --------------------------------------------
        # ROC Curve
        # --------------------------------------------

        st.subheader("ROC Curve")

        roc_df = pd.DataFrame({
            "False Positive Rate": metrics["fpr"],
            "True Positive Rate": metrics["tpr"]
        })

        st.line_chart(
            roc_df,
            x="False Positive Rate",
            y="True Positive Rate"
        )

        st.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.4f}"
        )

        st.caption(
            "Shows the relationship between the true positive rate "
            "and false positive rate across thresholds."
        )

        st.divider()

        # --------------------------------------------
        # Feature Importance
        # --------------------------------------------

        st.subheader("Feature Importance")

        if hasattr(model, "feature_importances_"):

            importance_df = pd.DataFrame({
                "Feature": FEATURES,
                "Importance": model.feature_importances_
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            ).head(10)

            st.bar_chart(
                importance_df.set_index("Feature")
            )

            st.caption(
                "Top 10 features according to Random Forest impurity-based importance. "
                "This is not a causal explanation."
            )

        else:

            st.info(
                "Feature importance is not available for this model."
            )


# ============================================================
# 11. TRANSACTION ANALYZER PAGE
# ============================================================

elif page == "Transaction Analyzer":

    st.title("Transaction Analyzer")

    st.caption(
        "Submit a transaction to the Fraud Detection API."
    )

    mode = st.radio(
        "Analysis Mode",
        [
            "Demo Transaction",
            "Manual Input"
        ],
        horizontal=True
    )

    transaction = None
    submitted = False

    # --------------------------------------------
    # Demo mode
    # --------------------------------------------

    if mode == "Demo Transaction":

        if not DEMO_PATH.exists():

            st.error(
                "Demo data not found. Run dashboard/create_demo_data.py first."
            )

        else:

            with open(
                DEMO_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                demo_data = json.load(file)

            demo_choice = st.selectbox(
                "Choose a transaction",
                [
                    "Fraud Example",
                    "Legitimate Example"
                ]
            )

            key = (
                "fraud"
                if demo_choice == "Fraud Example"
                else "legitimate"
            )

            selected_demo = demo_data[key]

            transaction = selected_demo["features"]

            actual_label = selected_demo["actual_label"]

            if actual_label == 1:

                st.error(
                    "Dataset Ground Truth: FRAUD"
                )

            else:

                st.success(
                    "Dataset Ground Truth: LEGITIMATE"
                )

            st.info(
                "This is a real transaction selected from the validation dataset."
            )

            submitted = st.button(
                "Analyze Transaction",
                type="primary",
                use_container_width=True
            )

    # --------------------------------------------
    # Manual mode
    # --------------------------------------------

    else:

        st.info(
            "Enter all 30 numeric features. "
            "The default values are zero."
        )

        with st.form("manual_transaction"):

            transaction = {}

            transaction["Time"] = st.number_input(
                "Time",
                value=0.0,
                format="%.6f"
            )

            st.markdown("#### PCA Features")

            for start in range(1, 29, 3):

                columns = st.columns(3)

                for offset, col in enumerate(columns):

                    feature_number = start + offset

                    if feature_number <= 28:

                        feature_name = f"V{feature_number}"

                        with col:

                            transaction[feature_name] = st.number_input(
                                feature_name,
                                value=0.0,
                                format="%.6f"
                            )

            st.markdown("#### Transaction Amount")

            transaction["Amount"] = st.number_input(
                "Amount",
                min_value=0.0,
                value=0.0,
                format="%.2f"
            )

            submitted = st.form_submit_button(
                "Analyze Transaction",
                type="primary",
                use_container_width=True
            )

    # --------------------------------------------
    # Call API
    # --------------------------------------------

    if submitted and transaction is not None:

        if not check_api():

            st.error(
                "API is offline. Start the Docker container first."
            )

        else:

            try:

                result = analyze_transaction(transaction)

                save_transaction(
                    transaction,
                    result
                )

                st.rerun()

            except requests.exceptions.RequestException as error:

                st.error(
                    "Transaction analysis failed."
                )

                st.code(str(error))

    # --------------------------------------------
    # Display latest result
    # --------------------------------------------

    result = st.session_state.last_result

    if result is not None:

        st.divider()

        st.subheader("Latest Prediction")

        probability = result["fraud_probability"]

        prediction = result["prediction"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Fraud Probability",
            f"{probability:.4%}"
        )

        c2.metric(
            "Prediction",
            str(prediction)
        )

        c3.metric(
            "Decision",
            result["decision"]
        )

        st.write("Fraud Probability")

        st.progress(
            float(probability)
        )

        st.caption(
            f"Decision threshold: {THRESHOLD:.0%}"
        )

        if prediction == 1:

            st.error(
                "HIGH RISK — Potential Fraud Detected"
            )

        else:

            st.success(
                "LOW RISK — Classified as Legitimate"
            )


# ============================================================
# 12. TRANSACTION HISTORY PAGE
# ============================================================

elif page == "Transaction History":

    st.title("Transaction History")

    st.caption(
        "Transactions analyzed during the current Streamlit session."
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No transactions have been analyzed yet."
        )

    else:

        total = len(history)

        fraud_count = sum(
            item["prediction"] == 1
            for item in history
        )

        legitimate_count = total - fraud_count

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Transactions", total)
        c2.metric("Fraud Detected", fraud_count)
        c3.metric("Legitimate", legitimate_count)

        st.divider()

        history_df = pd.DataFrame(history)

        history_df = history_df.rename(
            columns={
                "id": "ID",
                "time": "Date",
                "amount": "Amount (RM)",
                "probability": "Fraud Probability",
                "prediction": "Prediction",
                "decision": "Decision"
            }
        )

        history_df["Fraud Probability"] = (
            history_df["Fraud Probability"].map(
                lambda value: f"{value:.4%}"
            )
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        if st.button("Clear History"):

            st.session_state.history = []
            st.session_state.last_result = None
            st.session_state.last_transaction = None

            st.rerun()
