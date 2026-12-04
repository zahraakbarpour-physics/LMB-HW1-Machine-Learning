from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANUAL_PATH = PROJECT_ROOT / "results" / "eeg_cv_summary.csv"

SINGLEM_PATH = (
    PROJECT_ROOT
    / "results"
    / "singlem_cross_validation"
    / "singlem_cv_summary.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = PROJECT_ROOT / "figures" / "eeg"

COMPARISON_PATH = OUTPUT_DIR / "eeg_feature_method_comparison.csv"
FIGURE_PATH = FIGURE_DIR / "eeg_feature_method_comparison.png"


def main():

    print("===== LOADING RESULTS =====")

    manual = pd.read_csv(MANUAL_PATH)
    singlem = pd.read_csv(SINGLEM_PATH)

    keys = ["classifier", "feature_selector"]

    manual = manual[
        keys + ["mean_macro_f1", "std_macro_f1"]
    ].rename(columns={
        "mean_macro_f1": "manual_mean_f1",
        "std_macro_f1": "manual_std_f1"
    })

    singlem = singlem[
        keys + ["mean_macro_f1", "std_macro_f1"]
    ].rename(columns={
        "mean_macro_f1": "singlem_mean_f1",
        "std_macro_f1": "singlem_std_f1"
    })

    comparison = pd.merge(
        manual,
        singlem,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    if len(comparison) != 8:
        raise ValueError(
            f"Expected 8 matching combinations, found {len(comparison)}"
        )

    comparison["difference"] = (
        comparison["singlem_mean_f1"]
        - comparison["manual_mean_f1"]
    )

    comparison["better_method"] = np.where(
        comparison["difference"] > 0,
        "SingLEM",
        np.where(
            comparison["difference"] < 0,
            "Manual",
            "Equal"
        )
    )

    comparison = comparison.sort_values(
        "difference",
        ascending=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\n===== COMPARISON TABLE =====")
    print(comparison.to_string(index=False))

    # --------------------------------------------------------
    # Plot comparison
    # --------------------------------------------------------

    labels = (
        comparison["classifier"]
        + "\n"
        + comparison["feature_selector"]
    )

    x = np.arange(len(comparison))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.bar(
        x - width / 2,
        comparison["manual_mean_f1"],
        width,
        yerr=comparison["manual_std_f1"],
        capsize=4,
        label="Handcrafted Features"
    )

    ax.bar(
        x + width / 2,
        comparison["singlem_mean_f1"],
        width,
        yerr=comparison["singlem_std_f1"],
        capsize=4,
        label="SingLEM Features"
    )

    ax.set_title(
        "Handcrafted Features vs SingLEM Features"
    )

    ax.set_ylabel("Mean Macro F1 Across Subjects")
    ax.set_xlabel("Classifier and Feature Selection Method")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n===== COMPARISON COMPLETED =====")
    print("Comparison CSV:", COMPARISON_PATH)
    print("Comparison figure:", FIGURE_PATH)


if __name__ == "__main__":
    main()