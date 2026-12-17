import os
import signal
import tempfile

import numpy as np
import pytest
import soundfile as sf

import i6_core.lib.audio as libaudio
from i6_core.lib.audio import audio_info, decode_audio, decode_audio_windows, distinct_channels

SAMPLE_RATE = 16000
CHANNEL_KWARGS = {"max_correlation": 0.99, "min_rms_ratio": 0.01}


def _noise(num_channels: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=0.1, size=(2 * SAMPLE_RATE, num_channels)).astype(np.float32)


def test_distinct_channels_mono():
    assert distinct_channels(_noise(1), **CHANNEL_KWARGS) == [0]


def test_distinct_channels_different():
    assert distinct_channels(_noise(2), **CHANNEL_KWARGS) == [0, 1]
    assert distinct_channels(_noise(3), **CHANNEL_KWARGS) == [0, 1, 2]


def test_distinct_channels_copies():
    wav = np.repeat(_noise(1), 2, axis=1)
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [0]
    wav[:, 0] *= 0.5  # a scaled copy is still a copy, the louder one is kept
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [1]


def test_distinct_channels_phase_inverted():
    wav = np.repeat(_noise(1), 2, axis=1)
    wav[:, 1] *= -1.0
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [0]


def test_distinct_channels_silent():
    wav = _noise(2)
    wav[:, 1] = 0.0
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [0]
    wav = _noise(2)
    wav[:, 0] = 0.0
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [1]
    assert distinct_channels(np.zeros((SAMPLE_RATE, 2), dtype=np.float32), **CHANNEL_KWARGS) == [0]


def test_distinct_channels_one_pair_of_copies():
    wav = _noise(3)
    wav[:, 2] = wav[:, 0]
    assert distinct_channels(wav, **CHANNEL_KWARGS) == [0, 1]


def test_distinct_channels_no_samples():
    for num_channels in (1, 2):
        with pytest.raises(ValueError, match="no audio samples"):
            distinct_channels(np.zeros((0, num_channels), dtype=np.float32), **CHANNEL_KWARGS)


def test_run_ffmpeg_errors():
    with pytest.raises(RuntimeError, match="exit code 3: bad file"):
        libaudio._run_ffmpeg(["sh", "-c", "echo bad file >&2; exit 3"])
    with pytest.raises(RuntimeError):  # crashed, probably because of the file
        libaudio._run_ffmpeg(["sh", "-c", f"kill -{int(signal.SIGSEGV)} $$"])
    for signum in (signal.SIGKILL, signal.SIGTERM):  # killed from outside
        with pytest.raises(ChildProcessError):
            libaudio._run_ffmpeg(["sh", "-c", f"kill -{int(signum)} $$"])


def test_torchcodec_error_without_ffmpeg(monkeypatch):
    class RejectingDecoder:
        def __init__(self, audio_file, **kwargs):
            raise RuntimeError("torchcodec rejects it")

    def no_ffmpeg(cmd):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: RejectingDecoder)
    monkeypatch.setattr(libaudio, "_run_ffmpeg", no_ffmpeg)
    with pytest.raises(RuntimeError, match="torchcodec rejects it"):
        audio_info("x.wav")
    with pytest.raises(RuntimeError, match="torchcodec rejects it"):
        decode_audio("x.wav", sample_rate=SAMPLE_RATE)


def test_decode_audio_windows():
    wav = _noise(2)
    wav[: SAMPLE_RATE // 2, 1] = 0.0  # second channel silent in the first half second only
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_file = os.path.join(tmpdir, "audio.wav")
        sf.write(audio_file, wav, SAMPLE_RATE, subtype="FLOAT")
        try:
            decode_audio(audio_file, sample_rate=SAMPLE_RATE, max_seconds=0.1)
        except Exception:
            pytest.skip("neither torchcodec nor the ffmpeg CLI can decode audio")

        first = decode_audio(audio_file, sample_rate=SAMPLE_RATE, max_seconds=0.5)
        assert first.shape == (SAMPLE_RATE // 2, 2)
        assert distinct_channels(first, **CHANNEL_KWARGS) == [0]

        windows = decode_audio_windows(
            audio_file, sample_rate=SAMPLE_RATE, duration=2.0, num_windows=3, window_seconds=0.25
        )
        assert windows.shape == (3 * SAMPLE_RATE // 4, 2)
        np.testing.assert_allclose(windows[-SAMPLE_RATE // 4 :], wav[-SAMPLE_RATE // 4 :], atol=1e-6)
        assert distinct_channels(windows, **CHANNEL_KWARGS) == [0, 1]

        whole = decode_audio_windows(
            audio_file, sample_rate=SAMPLE_RATE, duration=2.0, num_windows=2, window_seconds=1.0
        )
        np.testing.assert_allclose(whole, wav, atol=1e-6)


def test_decode_audio_start_seconds_mp3():
    wav = np.random.default_rng(0).normal(scale=0.1, size=(10 * SAMPLE_RATE, 1)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_file = os.path.join(tmpdir, "audio.mp3")
        try:
            sf.write(audio_file, wav, SAMPLE_RATE)
            whole = decode_audio(audio_file, sample_rate=SAMPLE_RATE)
        except Exception:
            pytest.skip("cannot write or decode mp3")

        for start in (0, 5):
            part = decode_audio(audio_file, sample_rate=SAMPLE_RATE, start_seconds=float(start), max_seconds=2.0)
            assert part.shape == (2 * SAMPLE_RATE, 1)
            expected = whole[start * SAMPLE_RATE : (start + 2) * SAMPLE_RATE]
            assert np.corrcoef(part[:, 0], expected[:, 0])[0, 1] > 0.95
