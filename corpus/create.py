__all__ = ["AudioFilesToCorpusJob", "WriteCorpusJob"]

import json
import os

from sisyphus import Job, Task, tk

import i6_core.lib.corpus as libcorpus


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


def _probe_tracks(args: tuple[str, dict]) -> tuple[float, int, list[int | None]] | str:
    """
    :return: duration, number of channels and the tracks of the file, or the error if it cannot be decoded
    """
    from i6_core.lib.audio import decode_audio, distinct_channels

    audio_file, channel_kwargs = args
    try:
        wav = decode_audio(audio_file, sample_rate=channel_kwargs["sample_rate"])  # (T, C)
    except Exception as e:
        return str(e)
    num_channels = wav.shape[1]
    tracks = list(range(num_channels)) if distinct_channels(wav, **channel_kwargs) > 1 else [None]
    return wav.shape[0] / channel_kwargs["sample_rate"], num_channels, tracks


class AudioFilesToCorpusJob(Job):
    """
    Bliss corpus of one recording per audio file, named by the file name without extension, with one
    segment `1`, `2`, ... per channel covering the whole file and its `track`, or one segment without
    `track` (the downmix) for mono audio and channels that are copies (see `distinct_channels`).

    `corpus.xml.gz` holds the recordings sorted by name, `summary.json` the recordings, hours, tracks
    and the files that could not be decoded or are empty, which are left out.
    """

    sample_rate = 16000

    def __init__(
        self,
        *,
        audio_files: list[tk.Path],
        corpus_name: str,
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
    ):
        """
        :param audio_files: text files with one audio file path per line
        :param corpus_name: name of the corpus
        :param channel_check_seconds: audio seconds used to decide whether the channels differ
        :param channel_max_correlation: channels with a higher correlation are copies
        :param channel_min_rms_ratio: channels with a lower rms ratio are copies
        """
        self.audio_files = audio_files
        self.corpus_name = corpus_name
        self.channel_check_seconds = channel_check_seconds
        self.channel_max_correlation = channel_max_correlation
        self.channel_min_rms_ratio = channel_min_rms_ratio

        self.out_corpus = self.output_path("corpus.xml.gz")
        self.out_summary = self.output_path("summary.json")

        self.rqmt = {"cpu": 8, "mem": 8, "time": 4}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        from concurrent.futures import ProcessPoolExecutor

        audio_files = []
        for audio_list in self.audio_files:
            with open(audio_list.get_path(), "rt") as f:
                audio_files += [line.strip() for line in f if line.strip()]
        names = [os.path.splitext(os.path.basename(f))[0] for f in audio_files]
        assert len(set(names)) == len(names), "audio file names are not unique"
        recordings = sorted(zip(names, audio_files))

        channel_kwargs = {
            "sample_rate": self.sample_rate,
            "max_seconds": self.channel_check_seconds,
            "max_correlation": self.channel_max_correlation,
            "min_rms_ratio": self.channel_min_rms_ratio,
        }
        with ProcessPoolExecutor(self.rqmt["cpu"]) as executor:
            probes = executor.map(
                _probe_tracks, [(audio_file, channel_kwargs) for _, audio_file in recordings], chunksize=64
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
                key = f"{num_channels}ch_{'split' if tracks != [None] else 'downmix'}"
                summary["tracks"][key] = summary["tracks"].get(key, 0) + 1

        c.dump(self.out_corpus.get_path())
        with open(self.out_summary.get_path(), "wt") as f:
            json.dump(summary, f, indent=2)
