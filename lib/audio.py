__all__ = ["audio_info", "compute_rec_duration", "decode_audio", "decode_audio_windows", "distinct_channels"]


import functools
import json
import logging
import signal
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


# signals a decoder dies from because of the file it decodes, unlike e.g. SIGKILL when out of memory
CRASH_SIGNALS = frozenset({signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGILL})

# In seconds. The header and the decoded audio differ slightly also if both are right, e.g. by the encoder delay.
_DURATION_TOLERANCE = 0.5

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


def _open_torchcodec(audio_file: str, **kwargs):
    """
    Opens the first audio stream, like `a:0` of the ffmpeg CLI. By default, torchcodec picks FFmpeg's "best"
    stream instead, which can be a later one.

    :param kwargs: for torchcodec's `AudioDecoder`
    :return: torchcodec's `AudioDecoder`
    """
    AudioDecoder = _torchcodec_audio_decoder()
    decoder = AudioDecoder(audio_file, **kwargs)
    # The index counts streams of all types. It is 0 for ordinary audio files, which are then opened only once.
    for stream_index in range(decoder.stream_index):
        try:
            return AudioDecoder(audio_file, stream_index=stream_index, **kwargs)
        except Exception:  # not an audio stream, the error type depends on the torchcodec version
            continue
    return decoder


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
    :raises RuntimeError: if it fails or crashes, with its stderr
    :raises ChildProcessError: if it was killed from outside, which says nothing about the file
    """
    proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE)
    if proc.returncode < 0 and -proc.returncode not in CRASH_SIGNALS:
        raise ChildProcessError(f"{cmd[0]} was killed by signal {-proc.returncode}")
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{cmd[0]} failed with exit code {proc.returncode}: {stderr}")
    return proc.stdout


def audio_info(audio_file: str) -> tuple[float, int]:
    """
    Reads the duration and number of channels of the first audio stream from its header with torchcodec,
    else with ffprobe, which then needs to be on the `PATH`. Without a duration in the header, the audio
    is decoded (at a low sample rate) to measure it.

    The duration can be wrong, e.g. FFmpeg only estimates it from the bitrate for raw AAC and for VBR mp3 without
    a Xing header. `decode_audio_windows` checks it.

    :return: duration in seconds and number of channels
    """
    AudioDecoder = _torchcodec_audio_decoder()
    torchcodec_error = None
    if AudioDecoder is not None:
        try:
            metadata = _open_torchcodec(audio_file).metadata
        except Exception as e:
            _log_torchcodec_failure(audio_file)
            torchcodec_error = e
        else:
            if metadata.duration_seconds_from_header is not None:
                return float(metadata.duration_seconds_from_header), int(metadata.num_channels)
    try:
        stdout = _run_ffmpeg(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "stream=channels,duration:format=duration", "-of", "json", audio_file]
        )
    except FileNotFoundError:  # no ffprobe
        if torchcodec_error is not None:
            raise torchcodec_error from None
        if AudioDecoder is None:
            raise
        return _decoded_duration(audio_file), int(metadata.num_channels)
    info = json.loads(stdout)
    if not info.get("streams"):
        raise ValueError(f"no audio stream in {audio_file}")
    num_channels = int(info["streams"][0]["channels"])
    for duration in (info["streams"][0].get("duration"), info.get("format", {}).get("duration")):
        if duration not in (None, "N/A"):
            return float(duration), num_channels
    return _decoded_duration(audio_file), num_channels


def _decoded_duration(audio_file: str) -> float:
    """
    :return: duration in seconds, measured by decoding the whole file
    """
    sample_rate = 1000  # only to count samples, 1 ms precision
    return len(decode_audio(audio_file, sample_rate=sample_rate)) / sample_rate


def decode_audio(
    audio_file: str, *, sample_rate: int, start_seconds: float = 0.0, max_seconds: float | None = None
) -> np.ndarray:
    """
    Decodes and resamples the first audio stream in-process with torchcodec, else with the ffmpeg CLI,
    which then needs ffmpeg and ffprobe on the `PATH`. Both use ffmpeg's decoders and resampler.

    :param sample_rate: the audio is resampled to this rate
    :param start_seconds: decoding starts at this time, counted from the first sample of the stream
    :param max_seconds: only `max_seconds` of the audio from `start_seconds` on are decoded, None for all of it
    :return: (T, C) float32 waveform
    """
    kwargs = {"sample_rate": sample_rate, "start_seconds": start_seconds, "max_seconds": max_seconds}
    if _torchcodec_audio_decoder() is None:
        return _decode_audio_ffmpeg(audio_file, **kwargs)
    try:
        decoder = _open_torchcodec(audio_file, sample_rate=sample_rate)
        if start_seconds == 0.0 and max_seconds is None:
            samples = decoder.get_all_samples()
        else:
            # torchcodec counts from timestamp 0, mp3 streams begin later. Not `begin_stream_seconds`: torchcodec
            # before 0.9 does not have it for audio, and in 0.9 and 0.10 it is always 0 here.
            start = start_seconds + (decoder.metadata.begin_stream_seconds_from_header or 0.0)
            stop = start + max_seconds if max_seconds is not None else None
            samples = decoder.get_samples_played_in_range(start_seconds=start, stop_seconds=stop)
        wav = samples.data.numpy()  # (C, T)
    except Exception as e:
        _log_torchcodec_failure(audio_file)
        try:
            return _decode_audio_ffmpeg(audio_file, **kwargs)
        except FileNotFoundError:  # no ffmpeg or ffprobe
            raise e from None
    return np.ascontiguousarray(wav.T)  # (C, T) -> (T, C)


def _decode_audio_ffmpeg(
    audio_file: str, *, sample_rate: int, start_seconds: float, max_seconds: float | None
) -> np.ndarray:
    """
    :return: (T, C) float32 waveform of the first audio stream at `sample_rate`, of at most `max_seconds`
        from `start_seconds` on
    """
    num_channels = int(
        _run_ffmpeg(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "stream=channels", "-of", "csv=p=0", audio_file]
        ).split()[0]
    )
    seek = ["-ss", str(start_seconds)] if start_seconds > 0.0 else []
    limit = ["-t", str(max_seconds)] if max_seconds is not None else []
    raw = _run_ffmpeg(
        ["ffmpeg", "-nostdin", "-v", "error"]
        + seek
        + ["-i", audio_file, "-map", "0:a:0"]
        + limit
        + ["-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "-"]
    )
    return np.frombuffer(bytearray(raw), dtype=np.float32).reshape(-1, num_channels)


def decode_audio_windows(
    audio_file: str, *, sample_rate: int, duration: float, num_windows: int, window_seconds: float
) -> tuple[np.ndarray, float]:
    """
    Decodes `num_windows` windows spread evenly from the start to the end of the audio, e.g. at the start,
    middle and end for 3 (only at the end for 1), or all of it if it is not longer than the windows together.

    Also checks `duration`, and corrects it if it is wrong.

    :param duration: duration of the audio in seconds, e.g. from `audio_info`
    :return: (T, C) float32 waveform of the windows, concatenated, and the duration in seconds
    """
    # The duration in the header can be wrong: for some formats it is only an estimate (see `audio_info`), and
    # truncated files can still have their original one. Decoding every file as a whole to measure it would be too
    # slow for many long files, so the window at the end, which is needed anyway, is used as a check. It is
    # requested a bit longer than needed, so that
    #   - it has `window_seconds` of audio if the duration is right, since the audio then ends there,
    #   - it has less, or cannot be decoded at all, if the audio ends earlier,
    #   - it has more if the audio goes on.
    # Only in the last two cases the whole file is decoded, to measure the duration.
    if duration > num_windows * window_seconds:
        try:
            last = decode_audio(
                audio_file,
                sample_rate=sample_rate,
                start_seconds=duration - window_seconds,
                max_seconds=window_seconds + 2 * _DURATION_TOLERANCE,
            )
        except (OSError, MemoryError):  # says nothing about the file
            raise
        except Exception:  # torchcodec raises if there is no audio after the start
            last = None
        if last is None or abs(len(last) / sample_rate - window_seconds) > _DURATION_TOLERANCE:
            measured = _decoded_duration(audio_file)
            logging.warning(f"duration is {measured:.2f} s, not {duration:.2f} s as in the header: {audio_file}")
            duration = measured
            last = None
    if duration <= num_windows * window_seconds:
        wav = decode_audio(audio_file, sample_rate=sample_rate)
        return wav, len(wav) / sample_rate  # exact, so no check is needed

    starts = [float(start) for start in np.linspace(duration - window_seconds, 0.0, num_windows)][::-1]
    kwargs = {"sample_rate": sample_rate, "max_seconds": window_seconds}
    windows = [decode_audio(audio_file, start_seconds=start, **kwargs) for start in starts[:-1]]
    if last is None:
        last = decode_audio(audio_file, start_seconds=starts[-1], **kwargs)
    windows.append(last[: round(window_seconds * sample_rate)])
    return np.concatenate(windows), duration  # (T, C)


def distinct_channels(wav: np.ndarray, *, max_correlation: float, min_rms_ratio: float) -> list[int]:
    """
    Picks the channels that carry distinct signals. Of channels that are copies, also scaled or phase-inverted
    ones, the loudest is kept. Channels quieter than `min_rms_ratio` times the loudest, e.g. silent ones,
    are dropped.

    :param wav: (T, C) waveform
    :param max_correlation: two channels with a higher absolute correlation are copies
    :param min_rms_ratio: channels quieter than this times the loudest channel are dropped
    :return: the channels to keep, sorted, at least one
    :raises ValueError: if there are no samples
    """
    if len(wav) == 0:
        raise ValueError("no audio samples")
    wav = wav.astype(np.float64)
    wav = wav - wav.mean(0)  # (T, C)
    rms = np.sqrt((wav**2).mean(0))  # (C,)
    kept = []
    for c in np.argsort(-rms, kind="stable"):
        if kept and rms[c] <= min_rms_ratio * rms[kept[0]]:
            break  # all remaining channels are quieter still
        correlations = [abs((wav[:, c] * wav[:, k]).mean()) / max(rms[c] * rms[k], 1e-12) for k in kept]
        if all(correlation <= max_correlation for correlation in correlations):
            kept.append(int(c))
    return sorted(kept)
