"""
Script 2: Global Clinical Concordance  (Contribution 1)
========================================================
OUTPUTS:
  outputs/global_shap_values.npy
  outputs/shap_summary_plot.png
  outputs/global_concordance_barplot.png
  outputs/global_concordance_results.txt

Run after: script1_data_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ── 1. Load artefacts ─────────────────────────────────────────────────────────
df = pd.read_csv("data/processed.csv")
with open("data/model.pkl", "rb") as f:
    rf = pickle.load(f)

FEATURE_COLS = [c for c in df.columns if c != "target"]

FEATURE_LABELS = {
    "age":      "Age",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting BP",
    "chol":     "Serum Cholesterol",
    "fbs":      "Fasting Blood Sugar",
    "restecg":  "Resting ECG",
    "thalach":  "Max Heart Rate",
    "exang":    "Exercise Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Major Vessels (Fluoro)",
    "thal":     "Thalassemia"
}

# ── 2. Clinical reference ranking (literature-derived) ───────────────────────
# Source: ACC/AHA 2019 + ESC 2020 guidelines.  Rank 1 = most important.
CLINICAL_RANK = {
    "cp":       1,
    "thal":     2,
    "ca":       3,
    "oldpeak":  4,
    "exang":    5,
    "thalach":  6,
    "age":      7,
    "slope":    8,
    "trestbps": 9,
    "chol":     10,
    "sex":      11,
    "restecg":  12,
    "fbs":      13,
}

# ── 3. Compute SHAP values ────────────────────────────────────────────────────
print("Computing SHAP values ...")
X_full    = df[FEATURE_COLS]
explainer = shap.TreeExplainer(rf)
sv        = explainer.shap_values(X_full)

# Handle all output shapes: list, 2-D array, or 3-D array
if isinstance(sv, list):
    sv = sv[1]
elif hasattr(sv, "ndim") and sv.ndim == 3:
    sv = sv[:, :, 1]

np.save("outputs/global_shap_values.npy", sv)

# ── 4. Global importance and Spearman correlation ────────────────────────────
mean_abs_shap = np.abs(sv).mean(axis=0)

shap_df = pd.DataFrame({
    "feature":        FEATURE_COLS,
    "mean_abs_shap":  mean_abs_shap,
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

shap_df["shap_rank"]     = shap_df.index + 1
shap_df["clinical_rank"] = shap_df["feature"].map(CLINICAL_RANK)
shap_df["label"]         = shap_df["feature"].map(FEATURE_LABELS)

rho, pval = spearmanr(shap_df["shap_rank"], shap_df["clinical_rank"])

result_text = (
    "=== Global Clinical Concordance (Contribution 1) ===\n\n"
    f"Spearman rho = {rho:.4f}   p = {pval:.4f}\n\n"
    + shap_df[["label", "shap_rank", "clinical_rank", "mean_abs_shap"]].to_string(index=False)
)
print(result_text)
with open("outputs/global_concordance_results.txt", "w", encoding="utf-8") as f:
    f.write(result_text)

# ── 5. SHAP beeswarm summary plot ────────────────────────────────────────────
print("\nGenerating SHAP summary plot ...")
fig, ax = plt.subplots(figsize=(9, 6))
shap.summary_plot(
    sv, X_full,
    feature_names=[FEATURE_LABELS[c] for c in FEATURE_COLS],
    show=False
)
plt.title("SHAP Summary Plot — Global Feature Importance", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig("outputs/shap_summary_plot.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6. Side-by-side ranking bar chart ────────────────────────────────────────
print("Generating concordance bar chart ...")
plot_df    = shap_df.sort_values("shap_rank")
clin_sorted = shap_df.sort_values("clinical_rank")

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

axes[0].barh(plot_df["label"][::-1], plot_df["mean_abs_shap"][::-1],
             color="#4C72B0", edgecolor="white")
axes[0].set_xlabel("Mean |SHAP value|", fontsize=11)
axes[0].set_title("SHAP Global Ranking", fontsize=12)

axes[1].barh(clin_sorted["label"][::-1],
             (14 - clin_sorted["clinical_rank"])[::-1],
             color="#DD8452", edgecolor="white")
axes[1].set_xlabel("Clinical Importance (inverted rank)", fontsize=11)
axes[1].set_title("Literature-Derived Clinical Ranking", fontsize=12)

fig.suptitle(
    f"Global Concordance: Spearman rho = {rho:.3f}  (p = {pval:.4f})",
    fontsize=13, y=1.01
)
plt.tight_layout()
plt.savefig("outputs/global_concordance_barplot.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved: outputs/global_concordance_results.txt")
print("Saved: outputs/shap_summary_plot.png")
print("Saved: outputs/global_concordance_barplot.png")
print("\nScript 2 complete.")