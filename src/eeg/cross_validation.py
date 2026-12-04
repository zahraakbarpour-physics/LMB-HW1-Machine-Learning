
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.eeg.classifiers import get_classifiers
from src.eeg.feature_selection import get_feature_selectors


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "results" / "eeg_features.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

FOLD_RESULTS_PATH = RESULTS_DIR / "eeg_cv_fold_scores.csv"
SUBJECT_RESULTS_PATH = RESULTS_DIR / "eeg_cv_subject_scores.csv"
SUMMARY_PATH = RESULTS_DIR / "eeg_cv_summary.csv"
BEST_MODEL_PATH = RESULTS_DIR / "eeg_cv_best_model.csv"
BEST_SUBJECT_PATH = RESULTS_DIR / "eeg_cv_best_model_subjects.csv"
EXCLUDED_PATH = RESULTS_DIR / "eeg_excluded_subjects.csv"

N_SPLITS = 3
N_FEATURES = 20
RANDOM_STATE = 42

METADATA_COLUMNS = [
    "subject",
    "trial",
    "segment",
    "label"
]

CLASS_LABELS = [-1, 0, 1]


# ============================================================
# 2. LOAD FEATURE DATASET
# ============================================================

def load_feature_dataset():

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURES_PATH}"
        )

    df = pd.read_csv(FEATURES_PATH)

    missing_columns = [
        col for col in METADATA_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {missing_columns}"
        )

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No feature columns found.")

    if df[feature_columns].isnull().any().any():
        raise ValueError(
            "Feature dataset contains missing values."
        )

    if not np.isfinite(
        df[feature_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Feature dataset contains infinite values."
        )

    print("\n========== DATASET INFORMATION ==========")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Number of segments: {len(df)}")
    print(
        f"Number of subjects: {df['subject'].nunique()}"
    )
    print(
        f"Number of trials: "
        f"{df[['subject', 'trial']].drop_duplicates().shape[0]}"
    )

    return df, feature_columns


# ============================================================
# 3. VALIDATE SUBJECT DATA
# ============================================================

def validate_subject_data(subject_df, subject_id):

    trial_info = (
        subject_df[["trial", "label"]]
        .drop_duplicates()
        .copy()
    )

    # Each trial must have exactly one label.
    labels_per_trial = (
        trial_info.groupby("trial")["label"].nunique()
    )

    if (labels_per_trial != 1).any():
        raise ValueError(
            f"Subject {subject_id} has trials with "
            "inconsistent labels."
        )

    # Count trials in each class.
    class_counts = (
        trial_info["label"]
        .value_counts()
        .reindex(CLASS_LABELS, fill_value=0)
    )

    insufficient_classes = class_counts[
        class_counts < N_SPLITS
    ]

    if not insufficient_classes.empty:

        details = ", ".join(
            f"class {label}: {count} trials"
            for label, count in insufficient_classes.items()
        )

        raise ValueError(
            f"Subject {subject_id} does not have enough "
            f"trials for stratified {N_SPLITS}-fold CV. "
            f"{details}. At least {N_SPLITS} are required "
            "for every class."
        )

    return trial_info


# ============================================================
# 4. EVALUATE ONE SUBJECT
# ============================================================

def evaluate_subject(
    subject_df,
    feature_columns,
    subject_id,
    classifiers,
    selectors
):

    trial_info = validate_subject_data(
        subject_df,
        subject_id
    )

    # Split unique trials, not individual segments.
    # This prevents segments from the same trial
    # appearing in both training and testing sets.

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    X = subject_df[feature_columns].to_numpy(dtype=float)
    y = subject_df["label"].to_numpy()

    trial_ids = subject_df["trial"].to_numpy()

    unique_trials = trial_info["trial"].to_numpy()
    trial_labels = trial_info["label"].to_numpy()

    all_results = []

    for fold_number, (train_trial_idx, test_trial_idx) in enumerate(
        splitter.split(unique_trials, trial_labels),
        start=1
    ):

        train_trials = unique_trials[train_trial_idx]
        test_trials = unique_trials[test_trial_idx]

        train_mask = np.isin(trial_ids, train_trials)
        test_mask = np.isin(trial_ids, test_trials)

        X_train = X[train_mask]
        X_test = X[test_mask]

        y_train = y[train_mask]
        y_test = y[test_mask]

        # Verify that no trial is shared between train and test.
        if set(train_trials).intersection(set(test_trials)):
            raise RuntimeError(
                "Trial leakage detected between train and test."
            )

        # Map labels for XGBoost.
        # Original labels: -1, 0, 1
        # XGBoost labels:   0, 1, 2

        y_train_xgb = np.where(y_train == -1, 0, y_train + 1)

        # Calculate class weights using training data only.
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        for classifier_name, classifier in classifiers.items():

            for selector_name, selector in selectors.items():

                # All preprocessing and feature selection
                # are fitted only on the training fold.

                pipeline = Pipeline([
                    ("scaler", StandardScaler()),
                    ("selector", selector),
                    ("classifier", classifier)
                ])

                if classifier_name == "XGBoost":

                    pipeline.fit(
                        X_train,
                        y_train_xgb,
                        classifier__sample_weight=sample_weights
                    )

                    predictions = pipeline.predict(X_test)

                    # Convert predictions back to -1, 0, 1.
                    predictions = np.where(
                        predictions == 0,
                        -1,
                        predictions - 1
                    )

                else:

                    pipeline.fit(
                        X_train,
                        y_train
                    )

                    predictions = pipeline.predict(X_test)

                score = f1_score(
                    y_test,
                    predictions,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0
                )

                result = {
                    "subject": subject_id,
                    "fold": fold_number,
                    "classifier": classifier_name,
                    "feature_selector": selector_name,
                    "macro_f1": score,
                    "n_train_trials": len(train_trials),
                    "n_test_trials": len(test_trials)
                }

                all_results.append(result)

                print(
                    f"Subject {subject_id} | "
                    f"Fold {fold_number} | "
                    f"{classifier_name} | "
                    f"{selector_name} | "
                    f"Macro F1: {score:.4f}"
                )

    return all_results


# ============================================================
# 5. RUN CROSS-VALIDATION
# ============================================================

def run_cross_validation():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df, feature_columns = load_feature_dataset()

    classifiers = get_classifiers()

    selectors = get_feature_selectors(
        k=N_FEATURES,
        random_state=RANDOM_STATE
    )

    subjects = sorted(
        df["subject"].unique()
    )

    print("\n========== CROSS-VALIDATION SETUP ==========")
    print(f"Number of subjects: {len(subjects)}")
    print(f"Number of classifiers: {len(classifiers)}")
    print(f"Number of feature selectors: {len(selectors)}")
    print(f"Number of folds: {N_SPLITS}")
    print(f"Number of selected features: {N_FEATURES}")

    all_results = []
    excluded_subjects = []

    # --------------------------------------------------------
    # Evaluate subjects one by one.
    # Save intermediate results after every completed subject.
    # --------------------------------------------------------

    for subject_id in subjects:

        print(
            f"\n========== SUBJECT {subject_id} =========="
        )

        subject_df = df[
            df["subject"] == subject_id
        ].copy()

        try:

            validate_subject_data(
                subject_df,
                subject_id
            )

        except ValueError as error:

            print(f"SKIPPED: {error}")

            excluded_subjects.append({
                "subject": subject_id,
                "reason": str(error)
            })

            pd.DataFrame(
                excluded_subjects
            ).to_csv(
                EXCLUDED_PATH,
                index=False
            )

            continue

        subject_results = evaluate_subject(
            subject_df=subject_df,
            feature_columns=feature_columns,
            subject_id=subject_id,
            classifiers=classifiers,
            selectors=selectors
        )

        all_results.extend(subject_results)

        # Save fold results after each completed subject.
        pd.DataFrame(
            all_results
        ).to_csv(
            FOLD_RESULTS_PATH,
            index=False
        )

        # Save excluded subjects.
        pd.DataFrame(
            excluded_subjects
        ).to_csv(
            EXCLUDED_PATH,
            index=False
        )

        print(
            f"Saved interim results: {FOLD_RESULTS_PATH}"
        )

    # --------------------------------------------------------
    # Stop if no subject could be evaluated.
    # --------------------------------------------------------

    if not all_results:
        raise RuntimeError(
            "No subjects were successfully evaluated."
        )

    # ========================================================
    # 6. SUBJECT-LEVEL MEAN F1
    # ========================================================

    fold_df = pd.DataFrame(all_results)

    subject_scores = (
        fold_df
        .groupby(
            [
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
        SUBJECT_RESULTS_PATH,
        index=False
    )

    # ========================================================
    # 7. CROSS-SUBJECT MEAN AND STANDARD DEVIATION
    # ========================================================

    summary = (
        subject_scores
        .groupby(
            [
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
        SUMMARY_PATH,
        index=False
    )

    # ========================================================
    # 8. IDENTIFY BEST COMBINATION
    # ========================================================

    best_combination = summary.iloc[[0]].copy()

    best_combination.to_csv(
        BEST_MODEL_PATH,
        index=False
    )

    best_classifier = best_combination.iloc[0]["classifier"]
    best_selector = best_combination.iloc[0]["feature_selector"]

    best_subject_scores = subject_scores[
        (subject_scores["classifier"] == best_classifier)
        &
        (subject_scores["feature_selector"] == best_selector)
    ].copy()

    best_subject_scores.to_csv(
        BEST_SUBJECT_PATH,
        index=False
    )

    # ========================================================
    # 9. FINAL REPORT
    # ========================================================

    print("\n========== CROSS-VALIDATION COMPLETED ==========")

    print(
        f"\nSuccessfully evaluated subjects: "
        f"{subject_scores['subject'].nunique()}"
    )

    print(
        f"Excluded subjects: {len(excluded_subjects)}"
    )

    print("\n========== CROSS-SUBJECT SUMMARY ==========")

    print(
        summary.to_string(index=False)
    )

    print("\n========== BEST MODEL COMBINATION ==========")

    print(
        best_combination.to_string(index=False)
    )

    print("\n========== BEST MODEL: SUBJECT RESULTS ==========")

    print(
        best_subject_scores.to_string(index=False)
    )

    print("\n========== SAVED FILES ==========")

    print(FOLD_RESULTS_PATH)
    print(SUBJECT_RESULTS_PATH)
    print(SUMMARY_PATH)
    print(BEST_MODEL_PATH)
    print(BEST_SUBJECT_PATH)
    print(EXCLUDED_PATH)

    print("\nAll available results have been saved.")


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":
    run_cross_validation()
