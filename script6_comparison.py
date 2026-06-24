"""
Script 6: Comparison of Explainability Methods  (Contribution 6)
=================================================================
PURPOSE : Compare three explanation methods — SHAP (TreeExplainer),
          Permutation Importance, and LIME — on global ranking
          concordance with the clinical reference.  Reports pairwise
          Spearman correlations between methods and with clinical ranks.
OUTPUTS : outputs/method_comparison_results.txt
          outputs/method_comparison_plot.png
"""

import warnings
warnings.filterwarnings("ignore")   # suppress sklearn feature-name warnings cleanly

import numpy as np
import pandas as pd
import pickle
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# ── 1. Load artefacts ────────────────────────────────────────────────────────
df = pd.read_csv("data/processed.csv")
with open("data/model.pkl", "rb") as f:
    rf = pickle.load(f)

# --- FIX FOR VERSION MISMATCH (AttributeError: 'DecisionTreeClassifier' object has no attribute 'monotonic_cst') ---
if hasattr(rf, "estimators_"):
    for estimator in rf.estimators_:
        if not hasattr(estimator, "monotonic_cst"):
            estimator.monotonic_cst = None
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [c for c in df.columns if c != "target"]
FEATURE_LABELS = {
    "age":      "Age",
    "sex":      "Sex",
    "cp":       "Chest Pain",
    "trestbps": "Resting BP",
    "chol":     "Cholesterol",
    "fbs":      "Fasting BS",
    "restecg":  "Resting ECG",
    "thalach":  "Max HR",
    "exang":    "Ex. Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Major Vessels",
    "thal":     "Thalassemia"
}
CLINICAL_RANK = {
    "cp": 1, "thal": 2, "ca": 3, "oldpeak": 4, "exang": 5, "thalach": 6,
    "age": 7, "slope": 8, "trestbps": 9, "chol": 10, "sex": 11,
    "restecg": 12, "fbs": 13
}

# Keep everything as DataFrames so sklearn never complains about missing feature names
X = df[FEATURE_COLS]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 2. Method A: SHAP (TreeExplainer) ───────────────────────────────────────
print("Computing SHAP importance ...")
explainer = shap.TreeExplainer(rf)
sv = explainer.shap_values(X)          # X is a DataFrame here
if isinstance(sv, list):
    sv = sv[1]
elif sv.ndim == 3:
    sv = sv[:, :, 1]
shap_importance = np.abs(sv).mean(axis=0)

# ── 3. Method B: Permutation Importance ─────────────────────────────────────
print("Computing Permutation Importance ...")
# Pass X_test as a DataFrame (not .values) so feature names are preserved
perm_result = permutation_importance(
    rf, X_test, y_test,
    n_repeats=30,
    random_state=42,
    scoring="roc_auc"
)
perm_importance = perm_result.importances_mean

# ── 4. Method C: LIME (global approximation via mean over test set) ──────────
print("Computing LIME global importance (mean over test set) ...")
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,      # LIME needs a numpy array for training data
    feature_names=FEATURE_COLS,
    class_names=["No Disease", "Disease"],
    mode="classification",
    random_state=42
)

lime_weights = np.zeros(len(FEATURE_COLS))
N_LIME = min(50, len(X_test))

for i in range(N_LIME):
    # Pass .values[i] so LIME gets a plain numpy row (avoids internal shape issues)
    exp = lime_explainer.explain_instance(
        X_test.values[i],
        rf.predict_proba,
        num_features=len(FEATURE_COLS),
        top_labels=1
    )
    label = list(exp.local_exp.keys())[0]
    for feat_idx, weight in exp.local_exp[label]:
        lime_weights[feat_idx] += abs(weight)

lime_importance = lime_weights / N_LIME
print(f"  LIME computed over {N_LIME} test samples")

# ── 5. Build comparison dataframe ─────────────────────────────────────────────
def importance_to_rank(arr):
    """Rank 1 = highest importance."""
    return (len(arr) + 1 - pd.Series(arr).rank()).values

comp_df = pd.DataFrame({
    "feature":         FEATURE_COLS,
    "label":           [FEATURE_LABELS[c] for c in FEATURE_COLS],
    "clinical_rank":   [CLINICAL_RANK[c]  for c in FEATURE_COLS],
    "shap_rank":       importance_to_rank(shap_importance),
    "perm_rank":       importance_to_rank(perm_importance),
    "lime_rank":       importance_to_rank(lime_importance),
    "shap_importance": shap_importance,
    "perm_importance": perm_importance,
    "lime_importance": lime_importance,
})

# ── 6. Pairwise Spearman correlations ─────────────────────────────────────────
methods       = ["shap_rank", "perm_rank", "lime_rank", "clinical_rank"]
method_labels = ["SHAP", "Permutation", "LIME", "Clinical"]

n            = len(methods)
corr_matrix  = np.zeros((n, n))
pval_matrix  = np.zeros((n, n))

for i, m1 in enumerate(methods):
    for j, m2 in enumerate(methods):
        rho, pval            = spearmanr(comp_df[m1], comp_df[m2])
        corr_matrix[i, j]    = rho
        pval_matrix[i, j]    = pval

corr_df = pd.DataFrame(corr_matrix, index=method_labels, columns=method_labels)

# ── 7. Global CIR per method ─────────────────────────────────────────────────
IMPLAUSIBLE = {"chol", "fbs", "restecg"}
TOP_K = 3

def compute_global_cir(importance_arr, feature_cols, implausible, top_k):
    top_k_features = [feature_cols[j]
                      for j in np.argsort(importance_arr)[::-1][:top_k]]
    return int(any(f in implausible for f in top_k_features))

cir_shap = compute_global_cir(shap_importance, FEATURE_COLS, IMPLAUSIBLE, TOP_K)
cir_perm = compute_global_cir(perm_importance, FEATURE_COLS, IMPLAUSIBLE, TOP_K)
cir_lime = compute_global_cir(lime_importance, FEATURE_COLS, IMPLAUSIBLE, TOP_K)

# ── 8. Save results ───────────────────────────────────────────────────────────
result_lines = [
    "=== Explainability Method Comparison (Contribution 6) ===\n",
    "Spearman Correlation Matrix (all methods vs each other):",
    corr_df.round(4).to_string(),
    "",
    "Correlation with Clinical Reference Ranking:",
    f"  SHAP         : rho = {corr_df.loc['SHAP','Clinical']:.4f}",
    f"  Permutation  : rho = {corr_df.loc['Permutation','Clinical']:.4f}",
    f"  LIME         : rho = {corr_df.loc['LIME','Clinical']:.4f}",
    "",
    "Global CIR (Clinical Implausibility Rate) per method:",
    f"  SHAP         : {'Implausible' if cir_shap else 'Plausible'}",
    f"  Permutation  : {'Implausible' if cir_perm else 'Plausible'}",
    f"  LIME         : {'Implausible' if cir_lime else 'Plausible'}",
    "",
    "Feature Ranking Table (Rank 1 = most important):",
    comp_df[["label", "clinical_rank", "shap_rank",
             "perm_rank", "lime_rank"]].to_string(index=False),
]
result_text = "\n".join(result_lines)
print("\n" + result_text)

# utf-8 encoding fixes the UnicodeEncodeError on Windows
with open("outputs/method_comparison_results.txt", "w", encoding="utf-8") as f:
    f.write(result_text)
print("  Saved --> outputs/method_comparison_results.txt")

# ── 9. Plot ───────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# 9a. Heatmap of Spearman correlations
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, ax=axes[0], linewidths=0.5,
            annot_kws={"size": 11})
axes[0].set_title("Spearman Correlation Between Methods", fontsize=12)

# 9b. Side-by-side rank bars
x = np.arange(len(FEATURE_COLS))
w = 0.22
labels_sorted = [FEATURE_LABELS[c] for c in FEATURE_COLS]

axes[1].barh(x + 1.5 * w, comp_df["shap_rank"], w,
             label="SHAP",        color="#4C72B0", edgecolor="white")
axes[1].barh(x + 0.5 * w, comp_df["perm_rank"], w,
             label="Permutation", color="#55A868", edgecolor="white")
axes[1].barh(x - 0.5 * w, comp_df["lime_rank"], w,
             label="LIME",        color="#DD8452", edgecolor="white")
axes[1].barh(x - 1.5 * w, comp_df["clinical_rank"], w,
             label="Clinical",    color="#C44E52", edgecolor="white")
axes[1].set_yticks(x)
axes[1].set_yticklabels(labels_sorted, fontsize=8)
axes[1].set_xlabel("Rank (lower = more important)", fontsize=10)
axes[1].set_title("Feature Ranks: All Methods vs Clinical", fontsize=11)
axes[1].legend(fontsize=9, loc="lower right")
axes[1].invert_xaxis()

# 9c. Clinical concordance (rho) bar
rho_vals  = [
    corr_df.loc["SHAP",        "Clinical"],
    corr_df.loc["Permutation", "Clinical"],
    corr_df.loc["LIME",        "Clinical"],
]
bar_colors = ["#4C72B0", "#55A868", "#DD8452"]
axes[2].bar(["SHAP", "Permutation", "LIME"], rho_vals,
            color=bar_colors, edgecolor="white", width=0.45)
axes[2].set_ylabel("Spearman rho with Clinical Ranking", fontsize=11)
axes[2].set_title("Clinical Concordance\nby Method", fontsize=12)
axes[2].set_ylim(0, 1.1)
for bar, val in zip(axes[2].patches, rho_vals):
    axes[2].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=10)

plt.suptitle("Explainability Method Comparison: SHAP vs Permutation vs LIME",
             fontsize=13)
plt.tight_layout()
plt.savefig("outputs/method_comparison_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved --> outputs/method_comparison_plot.png")
print("\nScript 6 complete.")