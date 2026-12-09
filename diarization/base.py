"""
Speaker diarization of whole recordings, independent of the diarization model.
"""

__all__ = ["DiarizeRecordingsJob"]

import json
import logging
import os
import pathlib
from collections.abc import Iterator
from typing import Any

from sisyphus import Job, Task, tk


def _load_streams(
    audio_file: str, *, sample_rate: int, max_seconds: float, max_correlation: float, min_rms_ratio: float
):
    """
    :return: the number of channels of the file, the track per stream (None for the downmix) and the
        streams (S, T) at `sample_rate`: one per channel for distinct channels (see `distinct_channels`),
        else the downmix
    """
    import torch

    from i6_core.lib.audio import decode_audio, distinct_channels

    wav = decode_audio(audio_file, sample_rate=sample_rate)  # (T, C)
    num_channels = wav.shape[1]
    num_distinct = distinct_channels(
        wav,
        sample_rate=sample_rate,
        max_seconds=max_seconds,
        max_correlation=max_correlation,
        min_rms_ratio=min_rms_ratio,
    )
    if num_distinct > 1:
        return num_channels, list(range(num_channels)), torch.from_numpy(wav.T.copy())  # (T, C) -> (C, T)
    return num_channels, [None], torch.from_numpy(wav.mean(1, keepdims=True).T.copy())  # (T, C) -> (1, T)


def _synchronize():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class DiarizeRecordingsJob(Job):
    """
    Diarization of whole audio files, decoded with torchcodec or the ffmpeg CLI (see `decode_audio`). Channels
    carrying different signals (see `distinct_channels`) are diarized separately as tracks `0`, `1`, ..., other files
    as their downmix (track None).

    The recordings, sorted by name, are cut into `num_shards` contiguous shards of equal size (up to one), one task
    each. Per shard the task writes `diarization.<shard>.db`, the turns in the format of `i6_core.lib.diarization_db`
    (channel `track + 1`, 1 for the downmix, speaker `ch<channel>_<speaker>`), status `EMPTY` and no turns for audio
    shorter than `min_seconds`, and the recording properties `channels`, `tracks` and, unless empty, `t_diarization`
    (seconds). `corpus.<shard>.xml.gz` holds one segment per turn, named by the number of the turn, with its `track`
    and speaker `<name>_ch<channel>_<speaker>`, without orth.

    A task cuts its recordings into windows of at most half of `max_batch_cache_seconds` (duration times channels,
    probed by `num_probe_threads` threads ahead of the windows); `num_decode_threads` threads decode the next window
    while the current one is diarized. The streams, one per track, are diarized by `_diarize_streams`, which
    subclasses implement with the scheduling their model needs. The diarized recordings are collected in part DBs in
    the work dir, each written once a window is done or after at most `part_max_recordings` recordings or
    `part_max_seconds`, so that an interrupted shard resumes.
    """

    sample_rate = 16000
    min_seconds = 1.0
    part_max_recordings = 1000
    part_max_seconds = 600.0

    def __init__(
        self,
        *,
        files: tk.Path | list[tk.Path] | None,
        corpus_name: str,
        python_site_pkg: tk.Path,
        diarization_model: str | tk.Path,
        num_shards: int,
        bliss_corpus: tk.Path | None = None,
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
        max_batch_cache_seconds: float = 9 * 3600.0,
        num_probe_threads: int = 16,
        num_decode_threads: int | None = None,
    ):
        """
        :param files: audio files, or a text file with one audio file path per line, the recordings named by the file
            name without extension; None for the recordings of `bliss_corpus`
        :param corpus_name: name of the corpora
        :param python_site_pkg: site-packages with the diarization toolkit
        :param diarization_model: model on the HuggingFace hub, or a local copy of it
        :param num_shards: number of tasks and corpus files, at most the number of recordings
        :param bliss_corpus: corpus whose recordings (incl. subcorpora) are diarized if `files` is None
        :param channel_check_seconds: audio seconds used to decide whether the channels differ
        :param channel_max_correlation: channels with a higher correlation are copies
        :param channel_min_rms_ratio: channels with a lower rms ratio are copies
        :param max_batch_cache_seconds: decoded audio held in memory at once, in seconds times channels; the
            current and the next window hold half of it each
        :param num_probe_threads: threads reading the durations and channels of the audio files
        :param num_decode_threads: audio decoding threads per task; None for the `cpu` of the rqmt
        """
        assert (files is None) != (bliss_corpus is None), "either files or bliss_corpus needed"
        self.files = files
        self.corpus_name = corpus_name
        self.python_site_pkg = python_site_pkg
        self.diarization_model = diarization_model
        self.num_shards = num_shards
        self.bliss_corpus = bliss_corpus
        self.channel_check_seconds = channel_check_seconds
        self.channel_max_correlation = channel_max_correlation
        self.channel_min_rms_ratio = channel_min_rms_ratio
        self.max_batch_cache_seconds = max_batch_cache_seconds
        self.num_probe_threads = num_probe_threads
        self.num_decode_threads = num_decode_threads

        self.out_dbs = {i: self.output_path(f"diarization.{i}.db") for i in range(1, num_shards + 1)}
        self.out_corpora = {i: self.output_path(f"corpus.{i}.xml.gz") for i in range(1, num_shards + 1)}
        self.out_summary = self.output_path("summary.json")

        self.rqmt = {"cpu": 4, "mem": 16, "gpu": 1, "gpu_mem": 16, "time": 12}

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt, args=range(1, self.num_shards + 1))
        yield Task("summarize", mini_task=True)

    def _model_name(self) -> str:
        """
        :return: the hub name or the path of the model
        """
        if isinstance(self.diarization_model, tk.Path):
            return self.diarization_model.get_path()
        return self.diarization_model

    def _recordings(self) -> list[tuple[str, str]]:
        """
        :return: `(name, audio file)` per recording, sorted by name
        """
        if self.files is None:
            import i6_core.lib.corpus as libcorpus

            corpus = libcorpus.Corpus()
            corpus.load(self.bliss_corpus.get_path())
            recordings = [(recording.name, recording.audio) for recording in corpus.all_recordings()]
        else:
            if isinstance(self.files, tk.Path):
                from i6_core.util import uopen

                with uopen(self.files, "rt") as f:
                    audio_files = [line.strip() for line in f if line.strip()]
            else:
                audio_files = [f.get_path() for f in self.files]
            recordings = [(pathlib.Path(f).stem, f) for f in audio_files]
        assert len({name for name, _ in recordings}) == len(recordings), "recording names are not unique"
        return sorted(recordings)

    def _shard(self, task_id: int) -> list[tuple[str, str]]:
        """
        :return: `(name, audio file)` of the recordings of the task
        """
        recordings = self._recordings()
        n = len(recordings)
        assert n >= self.num_shards, f"{n} recordings for num_shards={self.num_shards}"
        return recordings[(task_id - 1) * n // self.num_shards : task_id * n // self.num_shards]

    def _diarize_streams(self, streams: Iterator[tuple[Any, Any]]) -> Iterator[tuple[Any, list, float]]:
        """
        :param streams: `(key, (T,) audio at sample_rate)` per stream, decoded as they are taken
        :return: yields `(key, diarized (speaker, start, end), seconds)` per stream in any order, seconds being
            the time the model took for the stream
        """
        raise NotImplementedError

    def _channel_kwargs(self) -> dict[str, float]:
        """
        :return: the `distinct_channels` thresholds for `_load_streams`
        """
        return {
            "max_seconds": self.channel_check_seconds,
            "max_correlation": self.channel_max_correlation,
            "min_rms_ratio": self.channel_min_rms_ratio,
        }

    def run(self, task_id: int):
        from i6_core.lib.asr_results_db_parts import ASRResultsDBParts

        shard = self._shard(task_id)
        # tasks run in the job dir, work_path() is relative to the setup
        parts = ASRResultsDBParts(
            os.path.join("work", "db_parts", str(task_id)),
            max_recordings=self.part_max_recordings,
            max_seconds=self.part_max_seconds,
        )
        self._diarize_recordings([r for r in shard if r[0] not in parts.written], parts)
        parts.flush()
        meta = {"job": type(self).__name__, "model": self._model_name()}
        parts.merge(self.out_dbs[task_id].get_path(), [name for name, _ in shard], meta=meta)
        self._write_corpus(task_id, shard)

    def _windows(self, recordings: list[tuple[str, str]], probes) -> Iterator[list[tuple[str, str]]]:
        """
        :param probes: `(duration, channels)` per recording, in order
        :return: the recordings in order, cut into windows of at most half of `max_batch_cache_seconds` in seconds
            times channels
        """
        window, seconds = [], 0.0
        for recording, (duration, num_channels) in zip(recordings, probes):
            if window and seconds + duration * num_channels > self.max_batch_cache_seconds / 2:
                yield window
                window, seconds = [], 0.0
            window.append(recording)
            seconds += duration * num_channels
        if window:
            yield window

    def _diarize_recordings(self, recordings: list[tuple[str, str]], parts):
        """
        :param recordings: `(name, audio file)` of the recordings not yet diarized
        :param parts: `ASRResultsDBParts` the diarized recordings are added to
        """
        import functools
        from concurrent.futures import ThreadPoolExecutor

        from i6_core.lib.audio import probe_audio

        probe_pool = ThreadPoolExecutor(self.num_probe_threads)
        decode_pool = ThreadPoolExecutor(self.num_decode_threads or self.rqmt["cpu"])
        load = functools.partial(_load_streams, sample_rate=self.sample_rate, **self._channel_kwargs())
        pending = {}  # {name: recording with streams not yet diarized}
        window_remaining = {}  # {window index: recordings not yet diarized}
        num_done = 0

        def finish(name: str, entry: dict, segments: list | None):
            nonlocal num_done
            result = self._result(
                name, entry["audio_file"], **entry["kwargs"], segments=segments, seconds=entry["seconds"]
            )
            parts.add(name, **result)
            num_done += 1
            w = entry["window"]
            window_remaining[w] -= 1
            if window_remaining[w] == 0:
                del window_remaining[w]
                parts.flush()
                logging.info(f"window {w + 1} done, {num_done}/{len(recordings)} recordings diarized")

        def streams(windows, window, loading):
            w = 0
            while window is not None:
                loaded = [future.result() for future in loading]
                next_window = next(windows, None)
                loading = [decode_pool.submit(load, audio_file) for _, audio_file in next_window or []]
                window_remaining[w] = len(window)
                for (name, audio_file), (num_channels, tracks, recording_streams) in zip(window, loaded):
                    duration = recording_streams.shape[-1] / self.sample_rate
                    entry = {
                        "window": w,
                        "audio_file": audio_file,
                        "kwargs": {"duration": duration, "num_channels": num_channels, "tracks": tracks},
                        "segments": [None] * len(tracks),
                        "remaining": len(tracks),
                        "seconds": 0.0,
                    }
                    if duration < self.min_seconds:
                        finish(name, entry, None)
                        continue
                    pending[name] = entry
                    for k, stream in enumerate(recording_streams):
                        yield (name, k), stream
                loaded = None
                window = next_window
                w += 1

        try:
            windows = self._windows(
                recordings, probe_pool.map(probe_audio, [audio_file for _, audio_file in recordings])
            )
            # the first window is decoded while the subclass loads its model
            window = next(windows, None)
            loading = [decode_pool.submit(load, audio_file) for _, audio_file in window or []]
            for (name, k), segments, seconds in self._diarize_streams(streams(windows, window, loading)):
                entry = pending[name]
                entry["segments"][k] = segments
                entry["seconds"] += seconds
                entry["remaining"] -= 1
                if entry["remaining"] == 0:
                    del pending[name]
                    finish(name, entry, entry["segments"])
            assert not pending and not window_remaining, f"{len(pending)} recordings not finished"
        finally:
            probe_pool.shutdown(cancel_futures=True)
            decode_pool.shutdown(cancel_futures=True)

    def _result(
        self,
        name: str,
        audio_file: str,
        *,
        duration: float,
        num_channels: int,
        tracks: list[int | None],
        segments: list[list[tuple[str, float, float]]] | None,
        seconds: float,
    ) -> dict:
        """
        :param tracks: the track per stream, None for the downmix
        :param segments: the diarized `(speaker, start, end)` per stream, None for audio shorter than `min_seconds`
        :param seconds: the time the diarization took
        :return: the keyword arguments of `ASRResultsDBWriter.add_recording_arrays` for the recording
        """
        from i6_core.lib.diarization_db import turn_segments

        result = {
            "path": os.path.abspath(audio_file),
            "duration": duration,
            "properties": {"channels": num_channels, "tracks": len(tracks)},
        }
        if segments is None:
            return {**result, "segments": [], "status": "EMPTY"}
        turns = []
        for track, track_segments in zip(tracks, segments):
            channel = 1 if track is None else track + 1
            turns += [(f"ch{channel}_{speaker}", channel, start, end) for speaker, start, end in track_segments]
        turns.sort(key=lambda t: (t[2], t[3]))
        result["properties"]["t_diarization"] = seconds
        return {**result, "segments": turn_segments(name, turns)}

    def _write_corpus(self, task_id: int, shard: list[tuple[str, str]]):
        """
        Writes the corpus of the shard from its DB, the recordings in the order of the shard.
        """
        import i6_core.lib.corpus as libcorpus
        from i6_core.lib.asr_results_db import ASRResultsDBReader

        bliss_corpus = libcorpus.Corpus()
        bliss_corpus.name = self.corpus_name
        with ASRResultsDBReader(self.out_dbs[task_id].get_path()) as reader:
            for name, audio_file in shard:
                self._add_bliss_recording(bliss_corpus, reader.get_recording_arrays(name), audio_file=audio_file)
        corpus_path = self.out_corpora[task_id].get_path()
        bliss_corpus.dump(corpus_path + ".tmp.xml.gz")
        os.replace(corpus_path + ".tmp.xml.gz", corpus_path)

    @staticmethod
    def _add_bliss_recording(bliss_corpus, recording, *, audio_file: str):
        """
        :param recording: `RecordingInfo` of the DB
        """
        import i6_core.lib.corpus as libcorpus

        tracked = recording.properties["tracks"] > 1
        bliss_recording = libcorpus.Recording()
        bliss_recording.name = recording.name
        bliss_recording.audio = audio_file
        for turn in recording.segments:
            if turn.speaker.id not in bliss_corpus.speakers:
                speaker = libcorpus.Speaker()
                speaker.name = turn.speaker.id
                bliss_corpus.add_speaker(speaker)
            segment = libcorpus.Segment(
                start=turn.start,
                end=turn.end,
                track=turn.properties["channel"] - 1 if tracked else None,
                speaker_name=turn.speaker.id,
            )
            segment.name = turn.name.rsplit("/", 1)[-1]  # `<recording>/<n>` -> `<n>`
            bliss_recording.add_segment(segment)
        bliss_corpus.add_recording(bliss_recording)

    def summarize(self):
        from collections import Counter

        from i6_core.lib.asr_results_db import ASRResultsDBReader

        statuses, channels_to_tracks, num_speakers = Counter(), Counter(), Counter()
        audio_ms = speech_ms = t_diarization = 0.0
        for db in self.out_dbs.values():
            with ASRResultsDBReader(db.get_path()) as reader:
                for status, count, duration_ms in reader.execute(
                    "SELECT status, COUNT(*), SUM(duration_ms) FROM recordings GROUP BY status"
                ):
                    statuses[status] += count
                    audio_ms += duration_ms if status == "OK" else 0
                for channels, tracks, count in reader.execute(
                    "SELECT c.value, t.value, COUNT(*) FROM recording_properties c JOIN recording_properties t "
                    "ON t.recording_id = c.recording_id AND t.key = 'tracks' WHERE c.key = 'channels' GROUP BY 1, 2"
                ):
                    channels_to_tracks[f"{channels}->{tracks}"] += count
                t_diarization += reader.execute(
                    "SELECT TOTAL(value) FROM recording_properties WHERE key = 't_diarization'"
                ).fetchone()[0]
                speech_ms += reader.execute("SELECT TOTAL(end_ms - start_ms) FROM hypothesis_segments").fetchone()[0]
                for speakers, count in reader.execute(
                    "SELECT n, COUNT(*) FROM (SELECT COUNT(DISTINCT s.speaker) AS n FROM recordings r "
                    "LEFT JOIN hypothesis_segments s ON s.recording_id = r.id WHERE r.status = 'OK' GROUP BY r.id) "
                    "GROUP BY n"
                ):
                    num_speakers[speakers] += count
        audio = audio_ms / 1000
        summary = {
            "model": self._model_name(),
            "recordings": sum(statuses.values()),
            "empty_recordings": statuses["EMPTY"],
            "recordings_per_channels_and_tracks": dict(sorted(channels_to_tracks.items())),
            "hours": {"audio": audio / 3600, "diarized_speech": speech_ms / 1000 / 3600},
            "num_speakers_per_recording": dict(sorted(num_speakers.items())),
            "rtf_diarization": t_diarization / audio if audio else None,
            "gpu_hours": t_diarization / 3600,
        }
        with open(self.out_summary.get_path(), "wt") as f:
            json.dump(summary, f, indent=2)
