"""
Script 1: Data Loading, Preprocessing & Model Training
=======================================================
OUTPUTS:
  data/processed.csv
  data/X_test.csv
  data/y_test.csv
  data/model.pkl
  outputs/model_metrics.txt
"""

import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

os.makedirs("data",    exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── 1. Load data ─────────────────────────────────────────────────────────────
# The dataset must exist at data/processed.csv before running this script.
# To get the real UCI Heart Disease (Cleveland) data, run this once in Python:
#
#   import pandas as pd
#   COLS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
#           "exang","oldpeak","slope","ca","thal","target"]
#   df = pd.read_csv(
#       "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
#       header=None, names=COLS, na_values="?")
#   df["target"] = (df["target"] > 0).astype(int)
#   df = df.dropna().reset_index(drop=True)
#   df["ca"]   = df["ca"].astype(int)
#   df["thal"] = df["thal"].astype(int)
#   df.to_csv("data/processed.csv", index=False)
#
# Then run this script normally.

print("Loading Heart Disease dataset ...")
df = pd.read_csv("data/processed.csv")
print(f"  Shape        : {df.shape}")
print(f"  Target split : {df['target'].value_counts().to_dict()}")

# ── 2. Feature / target split ─────────────────────────────────────────────────
FEATURE_COLS = [c for c in df.columns if c != "target"]
X = df[FEATURE_COLS]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_test.to_csv("data/X_test.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)
print(f"  Train rows   : {len(X_train)}")
print(f"  Test rows    : {len(X_test)}")

# ── 3. Train Random Forest ────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]
acc     = accuracy_score(y_test, y_pred)
auc     = roc_auc_score(y_test, y_proba)
cv_auc  = cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean()
report  = classification_report(y_test, y_pred)

metrics_text = (
    f"Accuracy        : {acc:.4f}\n"
    f"ROC-AUC         : {auc:.4f}\n"
    f"CV-AUC (5-fold) : {cv_auc:.4f}\n\n"
    f"Classification Report:\n{report}"
)
print("\n" + metrics_text)

with open("outputs/model_metrics.txt", "w", encoding="utf-8") as f:
    f.write(metrics_text)

# ── 5. Save model ─────────────────────────────────────────────────────────────
with open("data/model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("Saved: data/model.pkl")
print("Saved: outputs/model_metrics.txt")
print("\nScript 1 complete.")