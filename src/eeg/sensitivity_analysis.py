from pathlib import Path

import pandas as pd

from src.eeg.cross_validation import (
    load_feature_dataset,
    validate_subject_data,
    evaluate_subject,
    N_SPLITS,
    RANDOM_STATE,
)

from src.eeg.classifiers import get_classifiers
from src.eeg.feature_selection import get_feature_selectors


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

K_VALUES = [10, 20, 30, 40]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "sensitivity_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fold_results = []
excluded_subjects = []


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df, feature_columns = load_feature_dataset()

subjects = sorted(df["subject"].unique())

print("\n========== SENSITIVITY ANALYSIS ==========")
print(f"Total subjects found: {len(subjects)}")
print(f"K values: {K_VALUES}")
print(f"Number of folds: {N_SPLITS}")
print(f"Random state: {RANDOM_STATE}")
print(f"Output directory: {OUTPUT_DIR}")


# ------------------------------------------------------------
# VALIDATE SUBJECTS ONCE
# ------------------------------------------------------------

eligible_subjects = []

for subject_id in subjects:

    subject_df = df[df["subject"] == subject_id].copy()

    try:
        validate_subject_data(subject_df, subject_id)
        eligible_subjects.append(subject_id)

    except ValueError as error:
        excluded_subjects.append({
            "subject": subject_id,
            "reason": str(error)
        })


print(f"\nEligible subjects: {len(eligible_subjects)}")
print(f"Excluded subjects: {len(excluded_subjects)}")


# ------------------------------------------------------------
# RUN ALL K VALUES
# ------------------------------------------------------------

for k in K_VALUES:

    print("\n" + "=" * 60)
    print(f"STARTING ANALYSIS WITH K = {k}")
    print("=" * 60)

    classifiers = get_classifiers()

    selectors = get_feature_selectors(
        k=k,
        random_state=RANDOM_STATE
    )

    for subject_id in eligible_subjects:

        print(f"\nEvaluating subject {subject_id} | K = {k}")

        subject_df = df[
            df["subject"] == subject_id
        ].copy()

        results = evaluate_subject(
            subject_df=subject_df,
            feature_columns=feature_columns,
            subject_id=subject_id,
            classifiers=classifiers,
            selectors=selectors
        )

        for result in results:
            result["n_features"] = k

        fold_results.extend(results)

    # Save intermediate results after each K.
    fold_df = pd.DataFrame(fold_results)

    fold_df.to_csv(
        OUTPUT_DIR / "sensitivity_fold_scores.csv",
        index=False
    )

    subject_scores = (
        fold_df
        .groupby(
            [
                "n_features",
                "subject",
                "classifier",
                "feature_selector"
            ],
            as_index=False
        )
        .agg(
            mean_macro_f1=("macro_f1", "mean"),
            std_fold_macro_f1=("macro_f1", "std")
        )
    )

    subject_scores.to_csv(
        OUTPUT_DIR / "sensitivity_subject_scores.csv",
        index=False
    )

    summary = (
        subject_scores
        .groupby(
            [
                "n_features",
                "classifier",
                "feature_selector"
            ],
            as_index=False
        )
        .agg(
            mean_macro_f1=("mean_macro_f1", "mean"),
            std_macro_f1=("mean_macro_f1", "std"),
            n_subjects=("subject", "nunique")
        )
        .sort_values(
            "mean_macro_f1",
            ascending=False
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "sensitivity_summary.csv",
        index=False
    )

    pd.DataFrame(excluded_subjects).to_csv(
        OUTPUT_DIR / "sensitivity_excluded_subjects.csv",
        index=False
    )

    print(f"\nCompleted K = {k}")
    print("Intermediate results saved.")


# ------------------------------------------------------------
# BEST COMBINATION FOR EACH K
# ------------------------------------------------------------

summary = pd.read_csv(
    OUTPUT_DIR / "sensitivity_summary.csv"
)

best_by_k = (
    summary
    .sort_values("mean_macro_f1", ascending=False)
    .groupby("n_features")
    .head(1)
    .sort_values("n_features")
)

best_by_k.to_csv(
    OUTPUT_DIR / "sensitivity_best_by_k.csv",
    index=False
)


# ------------------------------------------------------------
# FINAL REPORT
# ------------------------------------------------------------

print("\n========== BEST COMBINATION FOR EACH K ==========")
print(best_by_k.to_string(index=False))

overall_best = summary.loc[
    summary["mean_macro_f1"].idxmax()
]

print("\n========== OVERALL BEST RESULT ==========")
print(overall_best.to_string())

print("\n========== SENSITIVITY ANALYSIS COMPLETED ==========")
print(f"Total fold evaluations: {len(fold_results)}")
print(f"Results saved in: {OUTPUT_DIR}")

