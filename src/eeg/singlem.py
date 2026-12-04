
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from external.SingLEM.SingLEM.model import Config, EEGEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "external"
    / "SingLEM"
    / "SingLEM"
    / "checkpoints"
    / "singlem_downstream_excluded.pt"
)

SOURCE_SAMPLING_RATE = 500
TARGET_SAMPLING_RATE = 128
INPUT_SCALE = 0.01

TOKEN_LENGTH = 128
TOKEN_STRIDE = 96
FEATURE_DIM = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SingLEMFeatureExtractor:
    """Extract frozen SingLEM embeddings from two-channel EEG segments."""

    def __init__(self, checkpoint_path=CHECKPOINT_PATH, device=DEVICE):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"SingLEM checkpoint not found: {self.checkpoint_path}"
            )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint.get("input_unit") != "microvolt":
            raise ValueError("SingLEM checkpoint expects microvolt input.")

        if float(checkpoint["input_scale"]) != INPUT_SCALE:
            raise ValueError("Unexpected SingLEM input scale.")

        if float(checkpoint["sample_rate_hz"]) != TARGET_SAMPLING_RATE:
            raise ValueError("Unexpected SingLEM sampling rate.")

        config = Config()
        for key, value in checkpoint["model_config"].items():
            if not hasattr(config, key):
                raise ValueError(f"Unknown SingLEM config parameter: {key}")
            setattr(config, key, value)

        self.model = EEGEncoder(config)

        self.model.load_state_dict(
            checkpoint["encoder_state_dict"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.max_seq_len = config.max_seq_len

    @staticmethod
    def preprocess_signal(signal):
        """Resample a two-channel EEG segment from 500 Hz to 128 Hz."""

        signal = np.asarray(signal, dtype=np.float32)

        if signal.ndim != 2 or signal.shape[0] != 2:
            raise ValueError(
                f"Expected signal shape [2, samples], got {signal.shape}"
            )

        if not np.isfinite(signal).all():
            raise ValueError("EEG signal contains non-finite values.")

        # 500 Hz -> 128 Hz, using rational polyphase resampling.
        signal = resample_poly(signal, up=32, down=125, axis=-1)

        # Apply the scale specified by the pretrained checkpoint.
        signal = signal * INPUT_SCALE

        return signal.astype(np.float32, copy=False)

    @staticmethod
    def tokenize(signal):
        """Convert [channels, samples] into [channels, tokens, 128]."""

        starts = range(
            0,
            signal.shape[-1] - TOKEN_LENGTH + 1,
            TOKEN_STRIDE,
        )

        tokens = np.stack(
            [
                signal[:, start:start + TOKEN_LENGTH]
                for start in starts
            ],
            axis=1,
        )

        return tokens

    def extract_segment(self, signal):
        """Return one 32-dimensional feature vector."""

        prepared = self.preprocess_signal(signal)
        tokens = self.tokenize(prepared)

        if tokens.shape[1] > self.max_seq_len:
            raise ValueError(
                f"Token count {tokens.shape[1]} exceeds "
                f"maximum {self.max_seq_len}"
            )

        channel_embeddings = []

        with torch.inference_mode():
            for channel_idx in range(2):
                channel_tokens = torch.from_numpy(
                    np.ascontiguousarray(tokens[channel_idx])
                ).unsqueeze(0).to(self.device)

                embeddings, _, _ = self.model(channel_tokens)

                if embeddings.shape[-1] != FEATURE_DIM:
                    raise ValueError(
                        f"Expected embedding dimension {FEATURE_DIM}, "
                        f"got {embeddings.shape[-1]}"
                    )

                # Average the six token embeddings.
                channel_embedding = embeddings.mean(dim=1).squeeze(0)

                channel_embeddings.append(
                    channel_embedding.cpu().numpy()
                )

        feature_vector = np.concatenate(channel_embeddings).astype(
            np.float32,
            copy=False,
        )

        if feature_vector.shape != (32,):
            raise ValueError(
                f"Expected 32 features, got {feature_vector.shape}"
            )

        return feature_vector
