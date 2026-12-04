from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, ttest_rel, t


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANUAL_PATH = (
    PROJECT_ROOT / "results" / "eeg_cv_subject_scores.csv"
)

SINGLEM_PATH = (
    PROJECT_ROOT
    / "results"
    / "singlem_cross_validation"
    / "singlem_cv_subject_scores.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_PATH = OUTPUT_DIR / "eeg_statistical_comparison.csv"

ALPHA = 0.05


def holm_correction(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(n)
    running_max = 0.0

    for rank, index in enumerate(order):

        corrected = (n - rank) * p_values[index]
        running_max = max(running_max, corrected)

        adjusted[index] = min(running_max, 1.0)

    return adjusted


def main():

    print("===== LOADING SUBJECT-LEVEL RESULTS =====")

    manual = pd.read_csv(MANUAL_PATH)
    singlem = pd.read_csv(SINGLEM_PATH)

    keys = [
        "subject",
        "classifier",
        "feature_selector"
    ]

    manual = manual[
        keys + ["mean_macro_f1"]
    ].rename(columns={
        "mean_macro_f1": "manual_f1"
    })

    singlem = singlem[
        keys + ["mean_macro_f1"]
    ].rename(columns={
        "mean_macro_f1": "singlem_f1"
    })

    paired = pd.merge(
        manual,
        singlem,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    if paired.empty:
        raise ValueError("No matching subject-level results found.")

    if paired["subject"].nunique() != 13:
        raise ValueError(
            "Expected 13 common subjects, found "
            f"{paired['subject'].nunique()}."
        )

    paired["difference"] = (
        paired["singlem_f1"] - paired["manual_f1"]
    )

    print("Matched observations:", len(paired))
    print("Common subjects:", paired["subject"].nunique())

    # --------------------------------------------------------
    # Paired statistical tests for each configuration
    # --------------------------------------------------------

    results = []

    grouped = paired.groupby(
        ["classifier", "feature_selector"]
    )

    for (classifier, selector), group in grouped:

        group = group.sort_values("subject")

        manual_scores = group["manual_f1"].to_numpy()
        singlem_scores = group["singlem_f1"].to_numpy()

        differences = singlem_scores - manual_scores

        n = len(differences)
        mean_difference = np.mean(differences)
        std_difference = np.std(differences, ddof=1)

        # Paired t-test
        t_stat, t_p = ttest_rel(
            singlem_scores,
            manual_scores
        )

        # Wilcoxon signed-rank test
        if np.allclose(differences, 0):
            w_stat = 0.0
            w_p = 1.0
        else:
            w_stat, w_p = wilcoxon(
                singlem_scores,
                manual_scores,
                alternative="two-sided",
                method="auto"
            )

        # 95% confidence interval for mean paired difference
        standard_error = std_difference / np.sqrt(n)
        critical_value = t.ppf(0.975, df=n - 1)

        ci_lower = (
            mean_difference - critical_value * standard_error
        )

        ci_upper = (
            mean_difference + critical_value * standard_error
        )

        # Paired effect size: Cohen's dz
        if std_difference > 0:
            cohens_dz = mean_difference / std_difference
        else:
            cohens_dz = np.nan

        results.append({
            "classifier": classifier,
            "feature_selector": selector,
            "n_subjects": n,
            "manual_mean_f1": np.mean(manual_scores),
            "singlem_mean_f1": np.mean(singlem_scores),
            "mean_difference": mean_difference,
            "difference_std": std_difference,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "cohens_dz": cohens_dz,
            "wilcoxon_statistic": w_stat,
            "wilcoxon_p": w_p,
            "paired_t_statistic": t_stat,
            "paired_t_p": t_p
        })

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # Multiple-comparison correction
    # --------------------------------------------------------

    results_df["wilcoxon_p_holm"] = holm_correction(
        results_df["wilcoxon_p"].to_numpy()
    )

    results_df["significant_after_holm"] = (
        results_df["wilcoxon_p_holm"] < ALPHA
    )

    results_df["better_method"] = np.where(
        results_df["mean_difference"] > 0,
        "SingLEM",
        np.where(
            results_df["mean_difference"] < 0,
            "Manual",
            "Equal"
        )
    )

    results_df = results_df.sort_values(
        "mean_difference",
        ascending=False
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n===== PAIRED STATISTICAL COMPARISON =====")

    display_columns = [
        "classifier",
        "feature_selector",
        "mean_difference",
        "ci_95_lower",
        "ci_95_upper",
        "wilcoxon_p",
        "wilcoxon_p_holm",
        "significant_after_holm",
        "better_method"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n===== INTERPRETATION =====")

    significant = results_df[
        results_df["significant_after_holm"]
    ]

    print(
        "Significant configurations after Holm correction:",
        len(significant)
    )

    if significant.empty:
        print(
            "No configuration showed a statistically significant "
            "paired difference after multiple-comparison correction."
        )
    else:
        print(
            significant[
                [
                    "classifier",
                    "feature_selector",
                    "mean_difference",
                    "wilcoxon_p_holm"
                ]
            ].to_string(index=False)
        )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()