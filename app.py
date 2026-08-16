"""
app.py — Streamlit app for the Breast Cancer classification.

Features (per assignment Step 6):
  a. CSV upload for test data
  b. Model selection dropdown
  c. Display of evaluation metrics
  d. Confusion matrix + classification report

"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Page config

st.set_page_config(
    page_title="Breast Cancer Classifier Comparison",
    layout="wide",
)

MODEL_DIR = Path(__file__).resolve().parent / "model"

# Maps the dropdown label with the pickle filename 
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}


def load_model(filename: str):
    with open(MODEL_DIR / filename, "rb") as f:
        return pickle.load(f)


def load_feature_columns():
    with open(MODEL_DIR / "feature_columns.json") as f:
        return json.load(f)


def load_training_metrics():
    """Metrics computed once during training (model/train_models.py)"""
    path = MODEL_DIR / "metrics_summary.csv"
    if path.exists():
        return pd.read_csv(path, index_col="Model")
    return None


# Sidebar — controls

st.sidebar.header("Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload test data (CSV)",
    type=["csv"],
    help="Upload the test_data.csv from this repo, or any CSV with the same "
         "30 feature columns plus a 'target' column (0 = malignant, 1 = benign).",
)

selected_model_name = st.sidebar.selectbox(
    "Select a model",
    options=list(MODEL_FILES.keys()),
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: Breast Cancer Wisconsin (Diagnostic) "
    "569 records, 30 features, binary classification."
)

# Main area

st.title("Breast Cancer Classification - Model Comparison")
st.write(
    "Upload the test dataset, pick a model from the sidebar, and see how it "
    "performs: accuracy, AUC, precision, recall, F1, MCC, a confusion matrix, "
    "and the full classification report."
)

feature_columns = load_feature_columns()

if uploaded_file is None:
    st.info("Upload `test_data.csv` (or a compatible CSV) from the sidebar to get started.")

    st.stop()


try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the uploaded file as CSV: {e}")
    st.stop()

missing_cols = set(feature_columns) - set(df.columns)
if missing_cols:
    st.error(
        f"Uploaded CSV is missing {len(missing_cols)} required feature column(s): "
        f"{sorted(missing_cols)}"
    )
    st.stop()

has_labels = "target" in df.columns

st.subheader("Preview of uploaded data")
st.dataframe(df.head())

X = df[feature_columns]

#Load selected model and predict
model_file = MODEL_FILES[selected_model_name]
model = load_model(model_file)

y_pred = model.predict(X)
y_proba = model.predict_proba(X)[:, 1]

st.subheader(f"Results - {selected_model_name}")

if has_labels:
    y_true = df["target"]

    # Metrics
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }

    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, f"{value:.4f}")

    # Confusion matrix
    st.markdown("#### Confusion Matrix")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    # Classification report
    st.markdown("#### Classification Report")
    report = classification_report(
        y_true, y_pred, target_names=["Malignant (0)", "Benign (1)"], output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose().round(4))

else:
    
    st.warning(
        "Uploaded CSV has no 'target' column, so evaluation metrics and the "
        "confusion matrix can't be computed. Showing predictions only."
    )
    pred_df = X.copy()
    pred_df["Predicted Class"] = y_pred
    pred_df["Predicted Probability (Benign)"] = y_proba.round(4)
    st.dataframe(pred_df.head(20))


