import os
import shutil
import signal
import subprocess as sp
import tempfile
import types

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

        windows, duration = decode_audio_windows(
            audio_file, sample_rate=SAMPLE_RATE, duration=2.0, num_windows=3, window_seconds=0.25
        )
        assert windows.shape == (3 * SAMPLE_RATE // 4, 2)
        assert duration == 2.0
        np.testing.assert_allclose(windows[-SAMPLE_RATE // 4 :], wav[-SAMPLE_RATE // 4 :], atol=1e-6)
        assert distinct_channels(windows, **CHANNEL_KWARGS) == [0, 1]

        whole, duration = decode_audio_windows(
            audio_file, sample_rate=SAMPLE_RATE, duration=2.0, num_windows=2, window_seconds=1.0
        )
        np.testing.assert_allclose(whole, wav, atol=1e-6)
        assert duration == 2.0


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


@pytest.mark.parametrize("num_windows", [1, 3])
@pytest.mark.parametrize("header_duration", [4.0, 8.0, 9.8, 10.0, 10.2, 12.0, 100.0])
def test_decode_audio_windows_wrong_duration(tmp_path, monkeypatch, header_duration, num_windows):
    wav = np.random.default_rng(0).normal(scale=0.1, size=(10 * SAMPLE_RATE, 1)).astype(np.float32)
    audio_file = str(tmp_path / "audio.wav")
    sf.write(audio_file, wav, SAMPLE_RATE, subtype="FLOAT")
    try:
        decode_audio(audio_file, sample_rate=SAMPLE_RATE, max_seconds=0.1)
    except Exception:
        pytest.skip("neither torchcodec nor the ffmpeg CLI can decode audio")

    measured = []
    decoded_duration = libaudio._decoded_duration
    monkeypatch.setattr(libaudio, "_decoded_duration", lambda f: measured.append(f) or decoded_duration(f))
    windows, duration = decode_audio_windows(
        audio_file, sample_rate=SAMPLE_RATE, duration=header_duration, num_windows=num_windows, window_seconds=1.0
    )
    if abs(header_duration - 10.0) < 0.5:  # within the tolerance, the whole file is not decoded
        assert not measured
        assert duration == header_duration
    else:
        assert measured == [audio_file]
        assert duration == pytest.approx(10.0, abs=0.01)
        assert len(windows) == pytest.approx(num_windows * SAMPLE_RATE, abs=0.01 * SAMPLE_RATE)
        np.testing.assert_allclose(windows[-SAMPLE_RATE // 2 :], wav[-SAMPLE_RATE // 2 :], atol=1e-6)


def test_torchcodec_first_audio_stream(monkeypatch):
    """
    A file with a video and two audio streams, of which torchcodec prefers the last.
    """

    class Decoder:
        def __init__(self, audio_file, *, stream_index=2):
            if stream_index == 0:
                raise ValueError("not an audio stream")
            self.stream_index = stream_index
            self.metadata = types.SimpleNamespace(duration_seconds_from_header=1.0, num_channels=stream_index)

    monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: Decoder)
    assert audio_info("x.mkv") == (1.0, 1)


@pytest.mark.parametrize("decoder", ["default", "ffmpeg"])
def test_first_audio_stream(tmp_path, monkeypatch, decoder):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("no ffmpeg CLI")
    if decoder == "ffmpeg":
        monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: None)
    for num_channels in (1, 2):
        sf.write(tmp_path / f"{num_channels}.wav", _noise(num_channels), SAMPLE_RATE)
    audio_file = str(tmp_path / "audio.mka")
    cmd = ["ffmpeg", "-v", "error", "-i", str(tmp_path / "1.wav"), "-i", str(tmp_path / "2.wav")]
    cmd += ["-map", "0", "-map", "1", "-disposition:a:0", "0", "-disposition:a:1", "default", audio_file]
    sp.run(cmd, check=True)
    assert audio_info(audio_file)[1] == 1
    assert decode_audio(audio_file, sample_rate=SAMPLE_RATE).shape[1] == 1


def test_decode_audio_start_seconds_old_torchcodec(monkeypatch):
    """
    torchcodec before 0.9 has no `begin_stream_seconds` for audio.
    """
    requested = []

    class Decoder:
        stream_index = 0
        metadata = types.SimpleNamespace(begin_stream_seconds_from_header=0.25)

        def __init__(self, audio_file, *, sample_rate):
            pass

        def get_samples_played_in_range(self, start_seconds, stop_seconds):
            requested.append((start_seconds, stop_seconds))
            return types.SimpleNamespace(data=types.SimpleNamespace(numpy=lambda: np.zeros((1, 8), dtype=np.float32)))

    monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: Decoder)
    assert decode_audio("x.mp3", sample_rate=8, start_seconds=5.0, max_seconds=1.0).shape == (8, 1)
    assert requested == [(5.25, 6.25)]
