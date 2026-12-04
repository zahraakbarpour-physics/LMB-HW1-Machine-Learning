from pathlib import Path
import numpy as np
from scipy.io import loadmat


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "eeg" / "Q2"


def load_dataset():
    all_trials = []

    subject_dirs = sorted(
        [p for p in DATA_DIR.iterdir() if p.is_dir()],
        key=lambda p: int(p.name)
    )

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name

        signal_files = list(
            subject_dir.glob("*emotion_preprocessed_epoch_InVideo_new.mat")
        )
        label_files = list(subject_dir.glob("*labels.mat"))

        if len(signal_files) != 1 or len(label_files) != 1:
            raise ValueError(f"Invalid files for subject {subject_id}")

        signals = loadmat(signal_files[0])["Preprocessed_trials"].ravel()
        labels = loadmat(label_files[0])["matching_ratings"].ravel()

        if len(signals) != len(labels):
            raise ValueError(f"Trial/label mismatch for subject {subject_id}")

        for trial_idx, (signal, label) in enumerate(zip(signals, labels)):
            signal = np.asarray(signal, dtype=np.float64)

            if signal.shape != (6, 5000):
                raise ValueError(
                    f"Unexpected shape {signal.shape} "
                    f"for subject {subject_id}, trial {trial_idx}"
                )

            # MATLAB channels 1 and 4 -> Python indices 0 and 3
            selected_channels = signal[[0, 3], :]

            all_trials.append({
                "subject": subject_id,
                "trial": trial_idx,
                "signal": selected_channels,
                "label": int(label)
            })

    return all_trials
