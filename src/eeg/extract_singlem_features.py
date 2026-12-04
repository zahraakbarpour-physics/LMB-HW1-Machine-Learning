
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eeg.data_loader import load_dataset
from src.eeg.segmentation import segment_trials
from src.eeg.singlem import SingLEMFeatureExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "singlem_features.csv"
INFO_PATH = RESULTS_DIR / "singlem_metadata.json"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("===== LOADING EEG DATA =====")
    trials = load_dataset()
    segments = segment_trials(trials)

    print(f"Trials: {len(trials)}")
    print(f"Segments: {len(segments)}")

    print("\n===== LOADING SINGLEM =====")
    extractor = SingLEMFeatureExtractor()
    print(f"Device: {extractor.device}")

    rows = []

    print("\n===== EXTRACTING SINGLEM FEATURES =====")

    for index, segment in enumerate(segments, start=1):
        features = extractor.extract_segment(segment["signal"])

        if not np.isfinite(features).all():
            raise ValueError(
                f"Non-finite features detected at segment {index}"
            )

        row = {
            "subject": segment["subject"],
            "trial": segment["trial"],
            "segment": segment["segment"],
            "label": segment["label"],
        }

        for feature_index, value in enumerate(features):
            row[f"singlem_{feature_index + 1:02d}"] = float(value)

        rows.append(row)

        if index % 50 == 0 or index == len(segments):
            print(f"Processed {index}/{len(segments)} segments")

    feature_df = pd.DataFrame(rows)

    expected_columns = 4 + 32

    if feature_df.shape != (945, expected_columns):
        raise ValueError(
            f"Unexpected feature dataset shape: {feature_df.shape}"
        )

    feature_columns = [
        col for col in feature_df.columns
        if col.startswith("singlem_")
    ]

    if feature_df[feature_columns].isna().any().any():
        raise ValueError("Missing values detected in SingLEM features.")

    if not np.isfinite(feature_df[feature_columns].to_numpy()).all():
        raise ValueError("Infinite values detected in SingLEM features.")

    feature_df.to_csv(OUTPUT_PATH, index=False)

    metadata = extractor.model.__class__.__name__
    info = {
        "model": "SingLEM",
        "checkpoint": "singlem_downstream_excluded.pt",
        "device": str(extractor.device),
        "source_sampling_rate_hz": 500,
        "target_sampling_rate_hz": 128,
        "input_scale": 0.01,
        "input_unit": "microvolt",
        "token_length": 128,
        "token_stride": 96,
        "embedding_dimension_per_channel": 16,
        "tokens_per_channel": 6,
        "aggregation": "mean across tokens",
        "final_feature_dimension": 32,
        "number_of_segments": len(feature_df),
        "feature_file": str(OUTPUT_PATH.relative_to(PROJECT_ROOT)),
    }

    with open(INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4)

    print("\n===== SINGLEM EXTRACTION COMPLETED =====")
    print("Dataset shape:", feature_df.shape)
    print("Feature columns:", len(feature_columns))
    print("Missing values:", feature_df.isna().sum().sum())
    print("Infinite values:", np.isinf(
        feature_df[feature_columns].to_numpy()
    ).sum())
    print("Saved features:", OUTPUT_PATH)
    print("Saved metadata:", INFO_PATH)


if __name__ == "__main__":
    main()
