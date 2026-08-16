import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Definite paths To work within the Streamlit application

THIS_DIR = Path(__file__).resolve().parent          
REPO_ROOT = THIS_DIR.parent                          
TEST_DATA_PATH = REPO_ROOT / "test_data.csv"
METRICS_PATH = THIS_DIR / "metrics_summary.csv"

RANDOM_STATE = 42  # fixed seed

# 2. Load dataset

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  

print(f"Dataset shape: {X.shape[0]} instances, {X.shape[1]} features")
print(f"Class balance:\n{y.value_counts()}\n")

# 3. Train/test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Save the test split (features + true label) as the CSV used 

test_df = X_test.copy()
test_df["target"] = y_test.values
test_df.to_csv(TEST_DATA_PATH, index=False)
print(f"Saved test data -> {TEST_DATA_PATH} ({test_df.shape[0]} rows)")

# 4. Define models

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Decision Tree": Pipeline([
        ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]),
    "kNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "Naive Bayes": Pipeline([
        ("clf", GaussianNB()),  # Gaussian since all 30 features are continuous
    ]),
    "Random Forest": Pipeline([
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ]),
}

# 5. Step to do Training, evaluation, and saving each model

results = []

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]  # prob of class "1" (benign)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    results.append(metrics)

    # Save the trained pipeline
    
    slug = name.lower().replace(" ", "_")
    model_path = THIS_DIR / f"{slug}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Trained & saved: {name} -> {model_path.name}")

# 6. Save metrics summary 

results_df = pd.DataFrame(results).set_index("Model").round(4)
results_df.to_csv(METRICS_PATH)

print("\n=== Metrics Summary ===")
print(results_df.to_string())
print(f"\nSaved metrics table -> {METRICS_PATH}")

# Also save the feature column order 
feature_order_path = THIS_DIR / "feature_columns.json"
with open(feature_order_path, "w") as f:
    json.dump(list(X.columns), f, indent=2)
print(f"Saved feature column order -> {feature_order_path}")
