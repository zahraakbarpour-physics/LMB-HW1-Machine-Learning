import numpy as np


def segment_trials(trials, segment_length=2500, hop_length=1250):
    segments = []

    for trial in trials:
        signal = trial["signal"]

        for start in range(
            0,
            signal.shape[1] - segment_length + 1,
            hop_length
        ):
            end = start + segment_length

            segments.append({
                "subject": trial["subject"],
                "trial": trial["trial"],
                "segment": len(segments),
                "signal": signal[:, start:end],
                "label": trial["label"]
            })

    return segments
