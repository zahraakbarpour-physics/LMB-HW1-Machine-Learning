
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "eeg"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load cross-validation results
# --------------------------------------------------

summary = pd.read_csv(
    RESULTS_DIR / "eeg_cv_summary.csv"
)

best_subjects = pd.read_csv(
    RESULTS_DIR / "eeg_cv_best_model_subjects.csv"
)


# --------------------------------------------------
# 3. Plot comparison of all 8 combinations
# --------------------------------------------------

summary = summary.sort_values(
    by="mean_macro_f1",
    ascending=False
)

labels = (
    summary["classifier"]
    + "\n"
    + summary["feature_selector"]
)

plt.figure(figsize=(12, 6))

plt.bar(
    labels,
    summary["mean_macro_f1"],
    yerr=summary["std_macro_f1"],
    capsize=5
)

plt.ylabel("Mean Macro F1")
plt.xlabel("Classifier + Feature Selection")
plt.title("Comparison of EEG Classification Methods")

plt.ylim(0, 0.55)
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

comparison_path = (
    FIGURES_DIR / "eeg_model_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 4. Plot best model performance per subject
# --------------------------------------------------

best_subjects = best_subjects.sort_values(
    by="subject"
)

plt.figure(figsize=(11, 6))

plt.bar(
    best_subjects["subject"].astype(str),
    best_subjects["mean_macro_f1"],
    yerr=best_subjects["std_fold_macro_f1"],
    capsize=5
)

plt.xlabel("Subject")
plt.ylabel("Mean Macro F1")
plt.title("SVM + Mutual Information Performance Across Subjects")

plt.ylim(0, 0.75)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

subject_path = (
    FIGURES_DIR / "eeg_best_model_subjects.png"
)

plt.savefig(
    subject_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 5. Print saved files
# --------------------------------------------------

print("===== VISUALIZATION COMPLETED =====")

print(f"Model comparison: {comparison_path}")
print(f"Subject performance: {subject_path}")

print("\nSaved figure files:")

for file in FIGURES_DIR.glob("*.png"):
    print(f"{file.name} | {file.stat().st_size} bytes")
