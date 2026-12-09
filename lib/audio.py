__all__ = ["compute_rec_duration", "decode_audio", "distinct_channels", "probe_audio"]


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


def probe_audio(audio_file: str) -> tuple[float, int]:
    """
    Reads the header of the first audio stream with soundfile or, for other formats, ffprobe.

    :return: the duration in seconds and the number of channels
    """
    import json

    try:
        with sf.SoundFile(audio_file) as f:
            return f.frames / f.samplerate, f.channels
    except Exception:
        out = sp.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "format=duration:stream=channels", "-of", "json", audio_file],
            text=True,
        )
    info = json.loads(out)
    # header-only files have no duration
    return float(info["format"].get("duration", 0.0)), int(info["streams"][0]["channels"])


def decode_audio(audio_file: str, *, sample_rate: int) -> np.ndarray:
    """
    Decodes and resamples the first audio stream in-process with torchcodec, else with the ffmpeg CLI,
    which then needs ffmpeg and ffprobe on the `PATH`. Both use ffmpeg's decoders and resampler.

    :param sample_rate: the audio is resampled to this rate
    :return: (T, C) float32 waveform
    """
    try:
        from torchcodec.decoders import AudioDecoder
    except ImportError:
        return _decode_audio_ffmpeg(audio_file, sample_rate=sample_rate)
    try:
        wav = AudioDecoder(audio_file, sample_rate=sample_rate).get_all_samples().data.numpy()  # (C, T)
    except Exception:
        logging.warning(f"torchcodec cannot decode {audio_file}, using the ffmpeg CLI", exc_info=True)
        return _decode_audio_ffmpeg(audio_file, sample_rate=sample_rate)
    return np.ascontiguousarray(wav.T)  # (C, T) -> (T, C)


def _decode_audio_ffmpeg(audio_file: str, *, sample_rate: int) -> np.ndarray:
    """
    :return: (T, C) float32 waveform of the first audio stream at `sample_rate`
    """
    num_channels = int(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=channels",
                "-of",
                "csv=p=0",
                audio_file,
            ],
            text=True,
        ).split()[0]
    )
    raw = sp.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", audio_file, "-map", "0:a:0"]
        + ["-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "-"],
        check=True,
        stdout=sp.PIPE,
    ).stdout
    return np.frombuffer(bytearray(raw), dtype=np.float32).reshape(-1, num_channels)


def distinct_channels(
    wav: np.ndarray, *, sample_rate: int, max_seconds: float, max_correlation: float, min_rms_ratio: float
) -> int:
    """
    :param wav: (T, C) waveform
    :param max_seconds: audio seconds used to decide whether the channels differ
    :return: the number of channels carrying different signals: 1 for mono audio and audio whose
        channels are copies of each other (correlation above `max_correlation` or one channel
        quieter than `min_rms_ratio` times the other), else the number of channels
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
