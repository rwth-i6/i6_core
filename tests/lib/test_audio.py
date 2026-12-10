import numpy as np

from i6_core.lib.audio import distinct_channels

SAMPLE_RATE = 16000
CHANNEL_KWARGS = {"sample_rate": SAMPLE_RATE, "max_seconds": 1.0, "max_correlation": 0.99, "min_rms_ratio": 0.01}


def _noise(num_channels: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=0.1, size=(2 * SAMPLE_RATE, num_channels)).astype(np.float32)


def test_distinct_channels_mono():
    assert distinct_channels(_noise(1), **CHANNEL_KWARGS) == 1


def test_distinct_channels_different():
    assert distinct_channels(_noise(2), **CHANNEL_KWARGS) == 2
    assert distinct_channels(_noise(3), **CHANNEL_KWARGS) == 3


def test_distinct_channels_copies():
    wav = np.repeat(_noise(1), 2, axis=1)
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 1
    wav[:, 1] *= 0.5  # a scaled copy is still a copy
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 1


def test_distinct_channels_phase_inverted():
    wav = np.repeat(_noise(1), 2, axis=1)
    wav[:, 1] *= -1.0  # its downmix would cancel out
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 2


def test_distinct_channels_silent():
    wav = _noise(2)
    wav[:, 1] = 0.0
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 1


def test_distinct_channels_any_pair_of_copies():
    wav = _noise(3)
    wav[:, 2] = wav[:, 0]
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 1


def test_distinct_channels_max_seconds():
    wav = _noise(2)
    wav[: SAMPLE_RATE // 2, 1] = wav[: SAMPLE_RATE // 2, 0]  # copies only in the first half second
    assert distinct_channels(wav, **{**CHANNEL_KWARGS, "max_seconds": 0.5}) == 1
    assert distinct_channels(wav, **CHANNEL_KWARGS) == 2
