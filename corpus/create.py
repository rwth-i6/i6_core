__all__ = ["AudioFilesToCorpusJob", "WriteCorpusJob"]

from collections import Counter
import json
import pathlib

from sisyphus import Job, Task, tk

import i6_core.lib.corpus as libcorpus
from i6_core.util import uopen


class WriteCorpusJob(Job):
    """
    Writes the Bliss corpus received as parameter into an output file.
    """

    def __init__(self, corpus: libcorpus.Corpus):
        self.corpus = corpus

        self.out_corpus_file = self.output_path("out.xml.gz")

    def tasks(self):
        yield Task("run", resume="run", mini_task=True)

    def run(self):
        self.corpus.dump(self.out_corpus_file.get_path())


def _init_probe_worker():
    """
    One thread per worker process, of which there is one per cpu.
    """
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


def _probe_tracks(args: tuple[str, dict, dict]) -> tuple[float, int, list[int]] | str:
    """
    :return: duration, number of channels and the tracks of the file, or the error if it cannot be decoded
    """
    from i6_core.lib.audio import audio_info, decode_audio_windows, distinct_channels

    audio_file, window_kwargs, channel_kwargs = args
    try:
        duration, num_channels = audio_info(audio_file)
        if duration <= 0.0 or num_channels == 1:
            return duration, num_channels, [0]
        wav = decode_audio_windows(audio_file, duration=duration, **window_kwargs)  # (T, C)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return duration, num_channels, distinct_channels(wav, **channel_kwargs)


class AudioFilesToCorpusJob(Job):
    """
    Bliss corpus of one recording per audio file, named by the file name without extension, with one
    segment `1`, `2`, ... covering the whole file per channel that carries a distinct signal, with the
    channel as its `track` (see `distinct_channels`). Of channels that are copies, the loudest is kept, and
    channels that are silent next to the loudest are dropped, so mono audio and stereo audio with copied
    channels get one segment.

    The duration is read from the file header (see `audio_info`). To decide which channels are distinct,
    only `channel_check_windows` windows of together `channel_check_seconds`, spread from the start to the
    end of the file, are decoded, so long files need little memory.

    `corpus.xml.gz` holds the recordings sorted by name, `summary.json` the recordings, hours, tracks
    and the files that could not be decoded or are empty, which are left out. The job fails, after writing
    `summary.json`, if no file could be decoded.
    """

    sample_rate = 16000

    def __init__(
        self,
        *,
        audio_files: tk.Path | list[tk.Path],
        corpus_name: str,
        channel_check_seconds: float = 60.0,
        channel_check_windows: int = 3,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
    ):
        """
        :param audio_files: the audio files, or a text file (optionally gzipped) with one audio file path per line
        :param corpus_name: name of the corpus
        :param channel_check_seconds: audio seconds used to decide which channels are distinct
        :param channel_check_windows: number of windows the `channel_check_seconds` are split into
        :param channel_max_correlation: channels with a higher absolute correlation are copies
        :param channel_min_rms_ratio: channels quieter than this times the loudest channel are dropped
        """
        self.audio_files = audio_files
        self.corpus_name = corpus_name
        self.channel_check_seconds = channel_check_seconds
        self.channel_check_windows = channel_check_windows
        self.channel_max_correlation = channel_max_correlation
        self.channel_min_rms_ratio = channel_min_rms_ratio

        self.out_corpus = self.output_path("corpus.xml.gz")
        self.out_summary = self.output_path("summary.json")

        self.rqmt = {"cpu": 8, "mem": 8, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def _recordings(self) -> list[tuple[str, str]]:
        """
        :return: (name, audio file) per recording, sorted by name
        """
        if isinstance(self.audio_files, tk.Path):
            with uopen(self.audio_files, "rt") as f:
                audio_files = [line.strip() for line in f if line.strip()]
        else:
            audio_files = [str(f) for f in self.audio_files]
        recordings = [(pathlib.Path(f).stem, f) for f in audio_files]
        duplicates = sorted(name for name, count in Counter(name for name, _ in recordings).items() if count > 1)
        assert not duplicates, f"audio file names are not unique: {duplicates[:10]}"
        return sorted(recordings)

    def run(self):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        recordings = self._recordings()
        window_kwargs = {
            "sample_rate": self.sample_rate,
            "num_windows": self.channel_check_windows,
            "window_seconds": self.channel_check_seconds / self.channel_check_windows,
        }
        channel_kwargs = {"max_correlation": self.channel_max_correlation, "min_rms_ratio": self.channel_min_rms_ratio}
        # fork, since workers started fresh (forkserver, the default since python 3.14) run in the job's work dir,
        # where sisyphus cannot find the recipes to import i6_core from
        with ProcessPoolExecutor(
            self.rqmt["cpu"], mp_context=multiprocessing.get_context("fork"), initializer=_init_probe_worker
        ) as executor:
            probes = executor.map(
                _probe_tracks,
                [(audio_file, window_kwargs, channel_kwargs) for _, audio_file in recordings],
                chunksize=64,
            )

            c = libcorpus.Corpus()
            c.name = self.corpus_name
            summary = {"recordings": 0, "hours": 0.0, "tracks": {}, "unreadable": [], "empty": []}
            for (name, audio_file), probe in zip(recordings, probes):
                if isinstance(probe, str):
                    summary["unreadable"].append({"name": name, "audio": audio_file, "error": probe})
                    continue
                duration, num_channels, tracks = probe
                if duration <= 0.0:
                    summary["empty"].append({"name": name, "audio": audio_file})
                    continue
                recording = libcorpus.Recording()
                recording.name = name
                recording.audio = audio_file
                for track in tracks:
                    segment = libcorpus.Segment(start=0.0, end=duration, track=track)
                    segment.name = str(len(recording.segments) + 1)
                    recording.add_segment(segment)
                c.add_recording(recording)
                summary["recordings"] += 1
                summary["hours"] += duration / 3600
                key = f"{num_channels}ch_{len(tracks)}tracks"
                summary["tracks"][key] = summary["tracks"].get(key, 0) + 1

        c.dump(self.out_corpus.get_path())
        with open(self.out_summary.get_path(), "wt") as f:
            json.dump(summary, f, indent=2)
        assert summary["recordings"] > 0, f"no audio file could be decoded, see {self.out_summary.get_path()}"
