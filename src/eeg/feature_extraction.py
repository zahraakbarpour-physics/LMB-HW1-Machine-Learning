
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch


FS = 500

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
    "gamma": (30, 45),
}


def extract_band_features(signal, low, high, frequencies, psd):
    """
    Extract 8 features from one frequency band.
    """

    signal = np.asarray(signal, dtype=float)

    # 1. Band-pass filtering
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    x = sosfiltfilt(sos, signal)

    # 2. Mean
    mean = np.mean(x)

    # 3. Standard deviation
    std = np.std(x)

    # Z-score normalization
    x_hat = (x - mean) / (std + 1e-12)

    # 4. Mean absolute first-order difference
    diff1 = np.abs(np.diff(x))
    mean_abs_diff1 = np.mean(diff1)

    # 5. Mean absolute normalized first-order difference
    diff1_norm = np.abs(np.diff(x_hat))
    mean_abs_diff1_norm = np.mean(diff1_norm)

    # 6. Mean absolute second-order difference
    diff2 = np.abs(x[2:] - x[:-2])
    mean_abs_diff2 = np.mean(diff2)

    # 7. Mean absolute normalized second-order difference
    diff2_norm = np.abs(x_hat[2:] - x_hat[:-2])
    mean_abs_diff2_norm = np.mean(diff2_norm)

    # 8. Relative Power Spectral Density
    # PSD is calculated from the original signal,
    # not from the band-pass filtered signal.

    band_mask = (
        (frequencies >= low) &
        (frequencies <= high)
    )

    band_power = np.trapezoid(
        psd[band_mask],
        frequencies[band_mask]
    )

    total_mask = (
        (frequencies >= 1) &
        (frequencies <= 100)
    )

    total_power = np.trapezoid(
        psd[total_mask],
        frequencies[total_mask]
    )

    relative_power = band_power / (total_power + 1e-12)

    # Differential entropy
    differential_entropy = 0.5 * np.log(
        2 * np.pi * np.e * (std ** 2) + 1e-12
    )

    return {
        "mean": mean,
        "std": std,
        "mean_abs_diff1": mean_abs_diff1,
        "mean_abs_diff1_norm": mean_abs_diff1_norm,
        "mean_abs_diff2": mean_abs_diff2,
        "mean_abs_diff2_norm": mean_abs_diff2_norm,
        "relative_power": relative_power,
        "differential_entropy": differential_entropy,
    }


def extract_segment_features(segment):
    """
    Extract 80 features from one EEG segment:
    2 channels x 5 frequency bands x 8 features.
    """

    features = {}

    for channel_idx, channel_name in enumerate(["right", "left"]):

        signal = np.asarray(
            segment["signal"][channel_idx],
            dtype=float
        )

        # Calculate PSD once from the original channel signal
        frequencies, psd = welch(
            signal,
            fs=FS,
            nperseg=1024
        )

        for band_name, (low, high) in BANDS.items():

            band_features = extract_band_features(
                signal,
                low,
                high,
                frequencies,
                psd
            )

            for feature_name, value in band_features.items():

                key = f"{channel_name}_{band_name}_{feature_name}"
                features[key] = value

    return features


def extract_dataset_features(segments):
    """
    Extract features from all EEG segments
    and return them as a Pandas DataFrame.
    """

    rows = []

    for segment in segments:

        row = {
            "subject": segment["subject"],
            "trial": segment["trial"],
            "segment": segment["segment"],
            "label": segment["label"],
        }

        row.update(extract_segment_features(segment))

        rows.append(row)

    return pd.DataFrame(rows)
