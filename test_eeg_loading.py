from collections import Counter
from src.eeg.data_loader import load_dataset
from src.eeg.segmentation import segment_trials

trials = load_dataset()
segments = segment_trials(trials)

print("Subjects:", len(set(t["subject"] for t in trials)))
print("Trials:", len(trials))
print("Segments:", len(segments))
print("Segment shape:", segments[0]["signal"].shape)
print("Labels:", Counter(s["label"] for s in segments))
