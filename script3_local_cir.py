"""
Script 3: Patient-Level Clinical Plausibility & CIR  (Contributions 2 & 3)
===========================================================================
PURPOSE : For every patient, find their top-K SHAP features and check
          whether each is clinically plausible.  Compute the
          Clinical Implausibility Rate (CIR) — our reproducible metric.
OUTPUTS : data/patient_cir.csv
          outputs/cir_results.txt
          outputs/local_plausibility_plot.png
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    "age":"Age","sex":"Sex","cp":"Chest Pain","trestbps":"Resting BP",
    "chol":"Cholesterol","fbs":"Fasting BS","restecg":"Resting ECG",
    "thalach":"Max HR","exang":"Ex. Angina","oldpeak":"ST Depression",
    "slope":"ST Slope","ca":"Major Vessels","thal":"Thalassemia"
}

# ── 2. Clinical implausibility definition ────────────────────────────────────
CLINICALLY_IMPLAUSIBLE = {"chol", "fbs", "restecg"}
TOP_K = 3   # evaluate top-3 SHAP features per patient

# ── 3. Recreate exact train/test split and compute SHAP ──────────────────────
X = df[FEATURE_COLS]
y = df["target"]

# Use the same split as script1 so indices are consistent
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Compute SHAP on the full dataset for stable values, then slice test rows
explainer = shap.TreeExplainer(rf)
sv_full   = explainer.shap_values(X)
if isinstance(sv_full, list):
    sv_full = sv_full[1]
elif sv_full.ndim == 3:
    sv_full = sv_full[:, :, 1]

# Use the actual DataFrame index of test rows
test_df_index = X_test.index.tolist()        # original row indices in df
sv_test       = sv_full[test_df_index]       # shape: (n_test, n_features)

# ── 4. Per-patient plausibility check ────────────────────────────────────────
records = []
for i, orig_idx in enumerate(test_df_index):
    patient_shap        = np.abs(sv_test[i])
    top_k_features      = [FEATURE_COLS[j]
                           for j in np.argsort(patient_shap)[::-1][:TOP_K]]
    implausible_features = [f for f in top_k_features if f in CLINICALLY_IMPLAUSIBLE]
    is_implausible       = int(len(implausible_features) > 0)

    records.append({
        "patient_idx":          orig_idx,
        "age":                  df.loc[orig_idx, "age"],
        "sex":                  df.loc[orig_idx, "sex"],
        "true_label":           y.loc[orig_idx],
        "predicted_label":      rf.predict(X.loc[[orig_idx]])[0],
        "top_1_feature":        top_k_features[0],
        "top_k_features":       "|".join(top_k_features),
        "implausible_features": "|".join(implausible_features) if implausible_features else "none",
        "is_implausible":       is_implausible,
    })

patient_df = pd.DataFrame(records)
patient_df.to_csv("data/patient_cir.csv", index=False)

# ── 5. Compute CIR ───────────────────────────────────────────────────────────
N   = len(patient_df)
CIR = patient_df["is_implausible"].mean()

# CIR by true label
cir_by_label = patient_df.groupby("true_label")["is_implausible"].mean()

# Which implausible feature appears most often
all_impl = [f for row in patient_df["implausible_features"]
            if row != "none" for f in row.split("|")]
from collections import Counter
impl_counts = Counter(all_impl)

result_lines = [
    "=== Patient-Level Plausibility & CIR (Contributions 2 & 3) ===\n",
    f"Patients evaluated (test set) : {N}",
    f"Top-K evaluated               : K = {TOP_K}",
    f"Clinically implausible set    : {CLINICALLY_IMPLAUSIBLE}",
    f"Implausible patients          : {patient_df['is_implausible'].sum()}",
    f"Clinical Implausibility Rate  : CIR = {CIR:.4f}  ({CIR*100:.1f}%)",
    "",
    "CIR by true disease label:",
    cir_by_label.to_string(),
    "",
    "Most frequent implausible features:",
    str(impl_counts.most_common()),
    "",
    "All implausible patients:",
    patient_df[patient_df["is_implausible"] == 1][
        ["patient_idx", "age", "sex", "top_k_features", "implausible_features"]
    ].to_string(index=False),
]
result_text = "\n".join(result_lines)
print(result_text)
with open("outputs/cir_results.txt", "w", encoding="utf-8") as f:
    f.write(result_text)

# ── 6. Plots ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 6a. CIR by true disease label
label_names = {0: "No Disease", 1: "Disease"}
cir_pct     = cir_by_label * 100
bars = axes[0].bar([label_names[k] for k in cir_pct.index], cir_pct.values,
                    color=["#4C72B0", "#DD8452"], edgecolor="white", width=0.45)
axes[0].set_ylabel("CIR (%)", fontsize=11)
axes[0].set_title("CIR by True Disease Label", fontsize=12)
axes[0].set_ylim(0, max(cir_pct.values) * 1.35)
for bar, val in zip(bars, cir_pct.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5, f"{val:.1f}%", ha="center", fontsize=10)

# 6b. Count of implausible patients per top-1 feature
top1_impl = patient_df[patient_df["is_implausible"] == 1]["top_1_feature"].value_counts()
top1_all  = patient_df["top_1_feature"].value_counts()
top1_df   = pd.DataFrame({"implausible": top1_impl, "total": top1_all}).fillna(0)
top1_df["pct_implausible"] = top1_df["implausible"] / top1_df["total"] * 100
top1_df = top1_df[top1_df["total"] > 0].sort_values("pct_implausible", ascending=False)
feat_labels = [FEATURE_LABELS.get(f, f) for f in top1_df.index]
bars2 = axes[1].bar(feat_labels, top1_df["pct_implausible"],
                     color="#C44E52", edgecolor="white", width=0.6)
axes[1].set_ylabel("% of patients where this is top-1 & implausible", fontsize=9)
axes[1].set_title("Implausibility Rate by Top-1 Feature", fontsize=12)
axes[1].tick_params(axis="x", rotation=30)
for bar, val in zip(bars2, top1_df["pct_implausible"]):
    if val > 0:
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.5, f"{val:.0f}%", ha="center", fontsize=9)

# 6c. Distribution: how many patients have 0 / 1 / 2 implausible features in top-K
impl_count_per_patient = patient_df["implausible_features"].apply(
    lambda x: 0 if x == "none" else len(x.split("|"))
)
dist = impl_count_per_patient.value_counts().sort_index()
axes[2].bar([str(k) for k in dist.index], dist.values,
             color="#55A868", edgecolor="white", width=0.5)
axes[2].set_xlabel("# Implausible Features in Top-3", fontsize=11)
axes[2].set_ylabel("Number of Patients", fontsize=11)
axes[2].set_title("Distribution of Implausible\nFeatures per Patient", fontsize=12)
for bar, val in zip(axes[2].patches, dist.values):
    axes[2].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, str(val), ha="center", fontsize=10)

fig.suptitle(f"Clinical Implausibility Rate (CIR) — Overall: {CIR*100:.1f}%  "
             f"({patient_df['is_implausible'].sum()}/{N} patients)",
             fontsize=13)
plt.tight_layout()
plt.savefig("outputs/local_plausibility_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved --> outputs/local_plausibility_plot.png")
print("\nScript 3 complete.")