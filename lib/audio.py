__all__ = ["audio_info", "compute_rec_duration", "decode_audio", "distinct_channels"]


import functools
import json
import logging
import subprocess as sp
import tempfile

import numpy as np
import soundfile as sf


def _compute_rec_duration_convert_to_wav(audio_file: str) -> float:
    """
    Tries to compute the recording duration by converting the file provided as parameter to wav.
    Needs ffmpeg to be installed in the system. Raises `FileNotFoundError` if not present.

    :return: Duration of :param:`audio_file` converted to wav.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_audio:  # Reserve a temporary file.
        # Convert to wav.
        sp.run(
            [
                "ffmpeg",
                "-loglevel",
                "quiet",
                "-i",
                audio_file,
                "-y",
                tmp_audio.name,
            ]  # Overwrite the temporary file.
        )
        return compute_rec_duration(tmp_audio.name)  # Now in wav format.


def compute_rec_duration(audio_file: str) -> float:
    """
    Computes the duration of a given recording in seconds.

    :param str audio_file: Path of the recording.
        The accepted formats are mp3, wav, aac or any audio format parseable by soundfile.
    """
    if audio_file.endswith("mp3"):
        try:
            from mutagen.mp3 import MP3

            return MP3(audio_file).info.length
        except ImportError:
            logging.warning(
                "The 'mutagen' module doesn't exist. We recommend installing it. "
                "Falling back to wav conversion (much slower)..."
            )
            try:
                return _compute_rec_duration_convert_to_wav(audio_file)
            except FileNotFoundError:
                # ffmpeg doesn't exist either.
                raise FileNotFoundError(
                    f"mutagen python module not found, required to calculate duration of mp3 file.\n"
                    "ffmpeg binary not found either, so mp3 -> wav conversion can't succeed.\n"
                    "Please either install the mutagen python module or the ffmpeg binary.\n"
                    f"Can't read duration of mp3 file: {audio_file}."
                )
    elif audio_file.endswith("aac"):
        # The aac format has unreliable timestamps. Convert to wav through ffmpeg for an accurate measurement.
        try:
            return _compute_rec_duration_convert_to_wav(audio_file)
        except FileNotFoundError:
            # ffmpeg doesn't exist.
            raise FileNotFoundError(
                "ffmpeg binary not found, so aac -> wav conversion can't succeed.\n"
                f"Refusing to give unreliable timestamp of aac file {audio_file}."
            )
    else:
        # Wav or any format parseable by soundfile.
        with sf.SoundFile(audio_file) as f:
            return f.frames / f.samplerate  # In seconds.


_torchcodec_failures = 0  # per process, to log the traceback only once


@functools.cache
def _torchcodec_audio_decoder():
    """
    Cached, so that the import is tried, and a failure logged, only once per process.

    :return: torchcodec's `AudioDecoder`, or None if torchcodec is not installed or cannot be imported
    """
    try:
        from torchcodec.decoders import AudioDecoder
    except ImportError:
        return None
    except Exception:  # some torchcodec versions load the FFmpeg libraries on import
        _log_torchcodec_failure(None)
        return None
    return AudioDecoder


def _log_torchcodec_failure(audio_file: str | None):
    """
    Logs that torchcodec failed and the ffmpeg CLI is used, with the traceback the first time in this process.
    To be called in an `except` block.
    """
    global _torchcodec_failures
    what = f"cannot decode {audio_file}" if audio_file is not None else "cannot be imported"
    logging.warning(f"torchcodec {what}, using the ffmpeg CLI", exc_info=_torchcodec_failures == 0)
    _torchcodec_failures += 1


def _run_ffmpeg(cmd: list[str]) -> bytes:
    """
    :return: stdout of the ffmpeg or ffprobe command
    :raises RuntimeError: if it fails, with its stderr
    """
    proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{cmd[0]} failed with exit code {proc.returncode}: {stderr}")
    return proc.stdout


def audio_info(audio_file: str) -> tuple[float, int]:
    """
    Reads the duration and number of channels of the first audio stream from its header with torchcodec,
    else with ffprobe, which then needs to be on the `PATH`. Without a duration in the header, the audio
    is decoded (at a low sample rate) to measure it.

    :return: duration in seconds and number of channels
    """
    AudioDecoder = _torchcodec_audio_decoder()
    if AudioDecoder is not None:
        try:
            metadata = AudioDecoder(audio_file).metadata
        except Exception:
            _log_torchcodec_failure(audio_file)
        else:
            if metadata.duration_seconds_from_header is not None:
                return float(metadata.duration_seconds_from_header), int(metadata.num_channels)
    info = json.loads(
        _run_ffmpeg(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "stream=channels,duration:format=duration", "-of", "json", audio_file]
        )
    )
    if not info.get("streams"):
        raise ValueError(f"no audio stream in {audio_file}")
    num_channels = int(info["streams"][0]["channels"])
    for duration in (info["streams"][0].get("duration"), info.get("format", {}).get("duration")):
        if duration not in (None, "N/A"):
            return float(duration), num_channels
    sample_rate = 1000  # only to count samples, 1 ms precision
    return len(decode_audio(audio_file, sample_rate=sample_rate)) / sample_rate, num_channels


def decode_audio(audio_file: str, *, sample_rate: int, max_seconds: float | None = None) -> np.ndarray:
    """
    Decodes and resamples the first audio stream in-process with torchcodec, else with the ffmpeg CLI,
    which then needs ffmpeg and ffprobe on the `PATH`. Both use ffmpeg's decoders and resampler.

    :param sample_rate: the audio is resampled to this rate
    :param max_seconds: only the first `max_seconds` of the audio are decoded, None for all of it
    :return: (T, C) float32 waveform
    """
    AudioDecoder = _torchcodec_audio_decoder()
    if AudioDecoder is None:
        return _decode_audio_ffmpeg(audio_file, sample_rate=sample_rate, max_seconds=max_seconds)
    try:
        decoder = AudioDecoder(audio_file, sample_rate=sample_rate)
        if max_seconds is None:
            samples = decoder.get_all_samples()
        else:
            samples = decoder.get_samples_played_in_range(stop_seconds=max_seconds)
        wav = samples.data.numpy()  # (C, T)
    except Exception:
        _log_torchcodec_failure(audio_file)
        return _decode_audio_ffmpeg(audio_file, sample_rate=sample_rate, max_seconds=max_seconds)
    return np.ascontiguousarray(wav.T)  # (C, T) -> (T, C)


def _decode_audio_ffmpeg(audio_file: str, *, sample_rate: int, max_seconds: float | None) -> np.ndarray:
    """
    :return: (T, C) float32 waveform of the first audio stream at `sample_rate`, of at most `max_seconds`
    """
    num_channels = int(
        _run_ffmpeg(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "stream=channels", "-of", "csv=p=0", audio_file]
        ).split()[0]
    )
    limit = ["-t", str(max_seconds)] if max_seconds is not None else []
    raw = _run_ffmpeg(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", audio_file, "-map", "0:a:0"]
        + limit
        + ["-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "-"]
    )
    return np.frombuffer(bytearray(raw), dtype=np.float32).reshape(-1, num_channels)


def distinct_channels(
    wav: np.ndarray, *, sample_rate: int, max_seconds: float, max_correlation: float, min_rms_ratio: float
) -> int:
    """
    Decides whether the channels carry different signals, all or nothing: with more than two channels, a
    single pair of copies makes them count as one, even if the other channels differ.

    :param wav: (T, C) waveform
    :param max_seconds: audio seconds used to decide whether the channels differ
    :param max_correlation: two channels with a higher correlation are copies
    :param min_rms_ratio: two channels of which one is quieter than this times the other, e.g. silent, count
        as copies: the louder one holds the signal
    :return: 1 for mono audio and audio of which any two channels are copies, else the number of channels
    """
    num_channels = wav.shape[1]
    if num_channels == 1:
        return 1
    wav = wav[: int(max_seconds * sample_rate)].astype(np.float64)
    wav = wav - wav.mean(0)  # (T, C)
    rms = np.sqrt((wav**2).mean(0))  # (C,)
    for i in range(num_channels):
        for j in range(i + 1, num_channels):
            rms_ratio = min(rms[i], rms[j]) / max(rms[i], rms[j], 1e-12)
            correlation = (wav[:, i] * wav[:, j]).mean() / max(rms[i] * rms[j], 1e-12)
            if correlation > max_correlation or rms_ratio < min_rms_ratio:
                return 1
    return num_channels
