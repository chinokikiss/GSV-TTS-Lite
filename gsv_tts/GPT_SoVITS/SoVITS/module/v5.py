from dataclasses import dataclass

V5_TEMPERATURE = 0.875
V5_REFERENCE_FRAMES = 500
V5_TOTAL_CHUNK_FRAMES = 1000
V5_MAX_TARGET_CHUNK_FRAMES = 640
V5_ROLLING_TAIL_FRAMES = 32
V5_VERSIONS = {"v5dev", "v5turbo"}
V5_AUDIO_CHANNELS = 100
V5_FEATURE_CHANNELS = 512


@dataclass(frozen=True)
class TaylorPolicy:
    warmup_steps: int = 3
    tail_full_steps: int = 1
    max_skip: int = 5


def reference_tail(features, mel):
    frames = min(features.shape[-1], mel.shape[-1])
    return features[..., :frames][..., -V5_REFERENCE_FRAMES:], mel[..., :frames][..., -V5_REFERENCE_FRAMES:]


def guided_velocity(positive, negative, scale):
    guidance = ((positive - negative).float() * scale).to(positive.dtype)
    return positive + guidance
