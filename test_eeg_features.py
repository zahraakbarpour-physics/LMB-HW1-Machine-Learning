from src.eeg.data_loader import load_dataset
from src.eeg.segmentation import segment_trials
from src.eeg.feature_extraction import extract_dataset_features

trials = load_dataset()
segments = segment_trials(trials)

features = extract_dataset_features(segments)

print("Feature dataset shape:", features.shape)
print("Expected:", (945, 84))
print("Feature columns:", len(features.columns) - 4)
print("Missing values:", features.isna().sum().sum())
print("Infinite values:", features.select_dtypes(include="number").isin([float("inf"), float("-inf")]).sum().sum())

features.to_csv("results/eeg_features.csv", index=False)
print("Saved: results/eeg_features.csv")
