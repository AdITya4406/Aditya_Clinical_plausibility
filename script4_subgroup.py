"""
Script 4: Subgroup Fairness Analysis  (Contribution 4)
=======================================================
PURPOSE : Split CIR by age group and sex, then test whether the
          differences are statistically significant.
OUTPUTS : outputs/subgroup_fairness_results.txt
          outputs/subgroup_cir_barplot.png
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 1. Load per-patient CIR data (written by script3) ────────────────────────
df = pd.read_csv("data/patient_cir.csv")

# ── 2. Create subgroup variables ─────────────────────────────────────────────
df["age_group"] = pd.cut(df["age"], bins=[0, 50, 60, 100],
                          labels=["<=50", "51-60", ">60"])
df["sex_label"] = df["sex"].map({0.0: "Female", 1.0: "Male"})

def cir_stats(group_col):
    out = (
        df.groupby(group_col, observed=True)["is_implausible"]
          .agg(["sum", "count", "mean"])
          .rename(columns={"sum": "n_implausible", "count": "n_total", "mean": "CIR"})
    )
    out["CIR_pct"] = (out["CIR"] * 100).round(2)
    return out

# ── 3. Sex subgroup ───────────────────────────────────────────────────────────
sex_cir = cir_stats("sex_label")
ct_sex  = pd.crosstab(df["sex_label"], df["is_implausible"])
# Ensure both columns (0 and 1) exist
for col in [0, 1]:
    if col not in ct_sex.columns:
        ct_sex[col] = 0
ct_sex = ct_sex[[0, 1]]

if ct_sex.min().min() < 5:
    _, p_sex = fisher_exact(ct_sex.values)
    test_sex = "Fisher's exact"
else:
    chi2, p_sex, dof, _ = chi2_contingency(ct_sex)
    test_sex = f"Chi-square (df={dof})"

# ── 4. Age-group subgroup ─────────────────────────────────────────────────────
age_cir = cir_stats("age_group")
ct_age  = pd.crosstab(df["age_group"], df["is_implausible"])
for col in [0, 1]:
    if col not in ct_age.columns:
        ct_age[col] = 0
ct_age = ct_age[[0, 1]]

if ct_age.min().min() < 5:
    # Use chi2 with continuity correction when cells are small
    chi2_age, p_age, dof_age, _ = chi2_contingency(ct_age)
    test_age = f"Chi-square (df={dof_age})"
else:
    chi2_age, p_age, dof_age, _ = chi2_contingency(ct_age)
    test_age = f"Chi-square (df={dof_age})"

# ── 5. Results text ───────────────────────────────────────────────────────────
overall_cir = df["is_implausible"].mean()
lines = [
    "=== Subgroup Fairness Analysis (Contribution 4) ===\n",
    f"Overall CIR: {overall_cir*100:.1f}%  ({df['is_implausible'].sum()}/{len(df)} patients)\n",
    "--- CIR by Sex ---",
    sex_cir.to_string(),
    f"\nStatistical test : {test_sex}",
    f"p-value          : {p_sex:.4f}  "
    f"{'** SIGNIFICANT **' if p_sex < 0.05 else '(not significant at p<0.05)'}",
    "\n--- CIR by Age Group ---",
    age_cir.to_string(),
    f"\nStatistical test : {test_age}",
    f"p-value          : {p_age:.4f}  "
    f"{'** SIGNIFICANT **' if p_age < 0.05 else '(not significant at p<0.05)'}",
]
result_text = "\n".join(lines)
print(result_text)
with open("outputs/subgroup_fairness_results.txt", "w", encoding="utf-8") as f:
    f.write(result_text)

# ── 6. Plots ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# --- Sex ---
sex_order  = ["Female", "Male"]
sex_vals   = sex_cir.reindex(sex_order)["CIR_pct"].fillna(0)
sex_colors = ["#c44e52", "#4c72b0"]
bars0 = axes[0].bar(sex_order, sex_vals, color=sex_colors, edgecolor="white", width=0.4)
axes[0].set_ylabel("CIR (%)", fontsize=11)
axes[0].set_title(f"CIR by Sex\n(p = {p_sex:.3f}, {test_sex})", fontsize=11)
axes[0].set_ylim(0, max(sex_vals.max(), 1) * 1.4)
axes[0].axhline(overall_cir * 100, color="black", linestyle="--",
                alpha=0.5, label=f"Overall CIR ({overall_cir*100:.1f}%)")
axes[0].legend(fontsize=9)
for bar, val in zip(bars0, sex_vals):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{val:.1f}%", ha="center", fontsize=10)
# Add sample sizes below bars
for j, grp in enumerate(sex_order):
    if grp in sex_cir.index:
        n = int(sex_cir.loc[grp, "n_total"])
        axes[0].text(j, -max(sex_vals.max(), 1) * 0.1,
                     f"n={n}", ha="center", fontsize=9, color="gray")

# --- Age group ---
age_order = ["<=50", "51-60", ">60"]
age_vals  = age_cir.reindex(age_order)["CIR_pct"].fillna(0)
age_colors = ["#55A868", "#C4A35A", "#DD8452"]
bars1 = axes[1].bar(age_order, age_vals, color=age_colors, edgecolor="white", width=0.4)
axes[1].set_ylabel("CIR (%)", fontsize=11)
axes[1].set_title(f"CIR by Age Group\n(p = {p_age:.3f}, {test_age})", fontsize=11)
axes[1].set_ylim(0, max(age_vals.max(), 1) * 1.4)
axes[1].axhline(overall_cir * 100, color="black", linestyle="--",
                alpha=0.5, label=f"Overall CIR ({overall_cir*100:.1f}%)")
axes[1].legend(fontsize=9)
for bar, val in zip(bars1, age_vals):
    axes[1].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{val:.1f}%", ha="center", fontsize=10)
for j, grp in enumerate(age_order):
    if grp in age_cir.index:
        n = int(age_cir.loc[grp, "n_total"])
        axes[1].text(j, -max(age_vals.max(), 1) * 0.1,
                     f"n={n}", ha="center", fontsize=9, color="gray")

fig.suptitle("Subgroup Fairness: Clinical Implausibility Rate by Demographics",
             fontsize=13)
plt.tight_layout()
plt.savefig("outputs/subgroup_cir_barplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved --> outputs/subgroup_cir_barplot.png")
print("\nScript 4 complete.")