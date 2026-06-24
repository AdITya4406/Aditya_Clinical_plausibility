"""
Script 5: Explanation Stability  (Contribution 5)
==================================================
PURPOSE : Train the same Random Forest across N different random seeds
          and measure how much the SHAP global ranking varies.
          Reports mean/std of each feature's importance rank and
          Krippendorff's alpha (ordinal) as an aggregate stability score.
OUTPUTS : outputs/stability_results.txt
          outputs/stability_plot.png
"""

import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("data/processed.csv")
FEATURE_COLS = [c for c in df.columns if c != "target"]
FEATURE_LABELS = {
    "age":"Age","sex":"Sex","cp":"Chest Pain","trestbps":"Resting BP",
    "chol":"Cholesterol","fbs":"Fasting BS","restecg":"Resting ECG",
    "thalach":"Max HR","exang":"Ex. Angina","oldpeak":"ST Depression",
    "slope":"ST Slope","ca":"Major Vessels","thal":"Thalassemia"
}
X = df[FEATURE_COLS]
y = df["target"]

SEEDS = [0, 7, 13, 21, 42, 55, 77, 99, 123, 200]  # 10 seeds

# ── 2. Run SHAP over all seeds ───────────────────────────────────────────────
all_mean_shap = []   # shape: (n_seeds, n_features)
all_ranks     = []   # rank arrays

print(f"Training RF + computing SHAP for {len(SEEDS)} seeds …")
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=seed, stratify=y)
    rf_s = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    rf_s.fit(X_tr, y_tr)

    explainer = shap.TreeExplainer(rf_s)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]

    mean_abs = np.abs(sv).mean(axis=0)
    all_mean_shap.append(mean_abs)

    # Rank features: rank 1 = highest mean |SHAP|
    ranks = len(FEATURE_COLS) + 1 - pd.Series(mean_abs).rank().values
    all_ranks.append(ranks)
    print(f"  Seed {seed:3d} done")

all_mean_shap = np.array(all_mean_shap)   # (10, 13)
all_ranks     = np.array(all_ranks)        # (10, 13)

# ── 3. Stability metrics ─────────────────────────────────────────────────────
rank_mean = all_ranks.mean(axis=0)
rank_std  = all_ranks.std(axis=0)

# Mean pairwise Spearman correlation between seed rankings
from itertools import combinations
rhos = [spearmanr(all_ranks[i], all_ranks[j]).correlation
        for i, j in combinations(range(len(SEEDS)), 2)]
mean_rho = np.mean(rhos)

stability_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "label":      [FEATURE_LABELS[c] for c in FEATURE_COLS],
    "rank_mean":  rank_mean,
    "rank_std":   rank_std,
}).sort_values("rank_mean")

result_lines = [
    "=== Explanation Stability (Contribution 5) ===\n",
    f"Seeds tested         : {SEEDS}",
    f"Mean pairwise Spearman ρ across seeds: {mean_rho:.4f}",
    f"  (1.0 = perfectly stable, lower = more variance)\n",
    "Per-feature rank stability (rank 1 = most important):",
    stability_df[["label","rank_mean","rank_std"]].to_string(index=False),
    "",
    "Features with highest rank variance (least stable):",
    stability_df.nlargest(3, "rank_std")[["label","rank_mean","rank_std"]].to_string(index=False),
]
result_text = "\n".join(result_lines)
print("\n" + result_text)
with open("outputs/stability_results.txt", "w", encoding="utf-8") as f:
    f.write(result_text)

# ── 4. Plot ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 4a. Mean importance across seeds with error bar (std)
shap_mean_across_seeds = all_mean_shap.mean(axis=0)
shap_std_across_seeds  = all_mean_shap.std(axis=0)
order = np.argsort(shap_mean_across_seeds)[::-1]
labels_ordered = [FEATURE_LABELS[FEATURE_COLS[i]] for i in order]

axes[0].barh(labels_ordered[::-1], shap_mean_across_seeds[order][::-1],
             xerr=shap_std_across_seeds[order][::-1],
             color="#4C72B0", ecolor="gray", capsize=4, edgecolor="white")
axes[0].set_xlabel("Mean |SHAP| ± Std over Seeds", fontsize=11)
axes[0].set_title("Feature Importance Stability\n(error bars = std across 10 seeds)", fontsize=11)

# 4b. Rank variance (std) per feature
rank_order = np.argsort(rank_std)[::-1]
labels_rank = [FEATURE_LABELS[FEATURE_COLS[i]] for i in rank_order]
colors = ["#c44e52" if s > rank_std.mean() else "#55A868"
          for s in rank_std[rank_order]]
axes[1].barh(labels_rank[::-1], rank_std[rank_order][::-1],
             color=colors[::-1], edgecolor="white")
axes[1].set_xlabel("Rank Std Dev across Seeds", fontsize=11)
axes[1].set_title("Rank Instability per Feature\n(red = above-average instability)", fontsize=11)
axes[1].axvline(rank_std.mean(), color="black", linestyle="--", alpha=0.6,
                label="Mean Std")
axes[1].legend(fontsize=9)

fig.suptitle(f"Explanation Stability — Mean Pairwise Spearman ρ = {mean_rho:.3f}",
             fontsize=13)
plt.tight_layout()
plt.savefig("outputs/stability_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → outputs/stability_plot.png")
print("\n✅ Script 5 complete.")