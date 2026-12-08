"""
Speaker diarization of whole recordings, independent of the diarization model.
"""

__all__ = ["DiarizeRecordingsJob"]

import contextlib
import json
import os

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


_worker = {}


def _init_worker(job: "DiarizeRecordingsJob"):
    _worker["job"] = job
    _worker["pipeline"] = job._load_pipeline()


def _process_in_worker(recording: tuple[str, str]) -> tuple[str, dict]:
    """
    :param recording: `(name, audio file)`
    :return: see `DiarizeRecordingsJob._process`
    """
    name, audio_file = recording
    return _worker["job"]._process(name, audio_file, pipeline=_worker["pipeline"])


@contextlib.contextmanager
def _written_locally(path: str):
    """
    :return: a path on local storage whose file is moved to `path` if the context exits without error
    """
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, os.path.basename(path))
        yield tmp_path
        shutil.move(tmp_path, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)


class DiarizeRecordingsJob(Job):
    """
    Diarization of whole audio files, decoded with ffmpeg (ffmpeg and ffprobe must be on the `PATH`).
    Channels carrying different signals (see `distinct_channels`) are diarized separately as tracks
    `0`, `1`, ..., other files as their downmix (track None).

    The recordings, named by the audio file name without extension, are sorted by name and cut into
    `num_shards` contiguous shards of equal size (up to one), one task each. Per shard the task writes
    `diarization.<shard>.db`, the turns in the format of `i6_core.lib.diarization_db` (channel `track + 1`,
    1 for the downmix, speaker `ch<channel>_<speaker>`), status `EMPTY` and no turns for audio shorter than a
    second, and the recording properties `channels`, `tracks` and, unless empty, `t_diarization` (seconds).
    `corpus.<shard>.xml.gz` holds one segment per turn with the same name, its `track` and speaker
    `<name>_ch<channel>_<speaker>`, without orth. The diarized recordings are collected in part DBs in the work
    dir, each written after at most `part_max_recordings` recordings or `part_max_seconds`, so that an
    interrupted shard resumes. Each task diarizes `num_workers` recordings at a time in separate processes, overlapping the
    CPU parts of the pipeline with the GPU. Subclasses implement `_load_pipeline`, `_sample_rate` and `_diarize`.
    """

    part_max_recordings = 1000
    part_max_seconds = 600.0

    def __init__(
        self,
        *,
        audio_files: list[tk.Path],
        corpus_name: str,
        python_site_pkg: tk.Path,
        diarization_model: str,
        num_shards: int,
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
        num_workers: int | None = None,
    ):
        """
        :param audio_files: text files with one audio file path per line
        :param corpus_name: name of the corpora
        :param python_site_pkg: site-packages with the diarization toolkit
        :param diarization_model: model on the HuggingFace hub
        :param num_shards: number of tasks and corpus files, at most the number of recordings
        :param channel_check_seconds: audio seconds used to decide whether the channels differ
        :param channel_max_correlation: channels with a higher correlation are copies
        :param channel_min_rms_ratio: channels with a lower rms ratio are copies
        :param num_workers: processes per task, each with its own pipeline on the GPU and `cpu // num_workers`
            CPU threads; None for one less than the `cpu` of the rqmt, at most 4
        """
        self.audio_files = audio_files
        self.corpus_name = corpus_name
        self.python_site_pkg = python_site_pkg
        self.diarization_model = diarization_model
        self.num_shards = num_shards
        self.channel_check_seconds = channel_check_seconds
        self.channel_max_correlation = channel_max_correlation
        self.channel_min_rms_ratio = channel_min_rms_ratio
        self.num_workers = num_workers

        self.out_dbs = {i: self.output_path(f"diarization.{i}.db") for i in range(1, num_shards + 1)}
        self.out_corpora = {i: self.output_path(f"corpus.{i}.xml.gz") for i in range(1, num_shards + 1)}
        self.out_summary = self.output_path("summary.json")

        self.rqmt = {"cpu": 4, "mem": 16, "gpu": 1, "gpu_mem": 16, "time": 12}

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt, args=range(1, self.num_shards + 1))
        yield Task("summarize", mini_task=True)

    def _recordings(self) -> list[tuple[str, str]]:
        """
        :return: `(name, audio file)` per recording, sorted by name
        """
        from i6_core.util import uopen

        audio_files = []
        for audio_list in self.audio_files:
            with uopen(audio_list, "rt") as f:
                audio_files += [line.strip() for line in f if line.strip()]
        names = [os.path.splitext(os.path.basename(f))[0] for f in audio_files]
        assert len(set(names)) == len(names), "audio file names are not unique"
        return sorted(zip(names, audio_files))

    def _shard(self, task_id: int) -> list[tuple[str, str]]:
        """
        :return: `(name, audio file)` of the recordings of the task
        """
        recordings = self._recordings()
        n = len(recordings)
        assert n >= self.num_shards, f"{n} recordings for num_shards={self.num_shards}"
        return recordings[(task_id - 1) * n // self.num_shards : task_id * n // self.num_shards]

    def _load_pipeline(self):
        """
        :return: the diarization pipeline on the GPU, passed to `_diarize`
        """
        raise NotImplementedError

    def _sample_rate(self, pipeline) -> int:
        """
        :return: the sample rate the pipeline expects
        """
        raise NotImplementedError

    def _diarize(self, pipeline, stream) -> list[tuple[str, float, float]]:
        """
        :param stream: (1, T) at `_sample_rate`
        :return: the diarized `(speaker, start, end)`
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

    def _num_workers(self) -> int:
        return self.num_workers or max(1, min(self.rqmt["cpu"] - 1, 4))

    def _set_num_threads(self, num_workers: int):
        # inherited by the spawned workers, avoids CPU oversubscription
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(max(1, self.rqmt["cpu"] // num_workers))

    def run(self, task_id: int):
        shard = self._shard(task_id)
        self._load_db_parts(task_id)
        self._diarize_shard([r for r in shard if r[0] not in self._db_written])
        self._flush_db_part()
        self._merge_db_parts(task_id, shard)

    def _diarize_shard(self, shard: list[tuple[str, str]]):
        """
        :param shard: `(name, audio file)` of the recordings not yet diarized
        """
        import multiprocessing

        num_workers = self._num_workers()
        self._set_num_threads(num_workers)
        with multiprocessing.get_context("spawn").Pool(num_workers, _init_worker, (self,)) as pool:
            for n, (name, result) in enumerate(pool.imap_unordered(_process_in_worker, shard)):
                self._add_db_recording(name, result)
                print(f"[{n + 1}/{len(shard)}] {name}", flush=True)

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
        :param segments: the diarized `(speaker, start, end)` per stream, None for audio shorter than a second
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

    def _process(self, name: str, audio_file: str, *, pipeline) -> tuple[str, dict]:
        """
        :return: the name and `_result` of the recording
        """
        import time

        sample_rate = self._sample_rate(pipeline)
        num_channels, tracks, streams = _load_streams(audio_file, sample_rate=sample_rate, **self._channel_kwargs())
        duration = streams.shape[-1] / sample_rate
        kwargs = {"duration": duration, "num_channels": num_channels, "tracks": tracks}
        if streams.shape[-1] < sample_rate:
            return name, self._result(name, audio_file, **kwargs, segments=None, seconds=0.0)
        _synchronize()
        start_time = time.monotonic()
        segments = [self._diarize(pipeline, stream[None]) for stream in streams]  # (T,) -> (1, T) per stream
        _synchronize()
        return name, self._result(name, audio_file, **kwargs, segments=segments, seconds=time.monotonic() - start_time)

    def _db_parts_dir(self, task_id: int) -> str:
        # tasks run in the job dir, work_path() is relative to the setup
        return os.path.join("work", "db_parts", str(task_id))

    def _load_db_parts(self, task_id: int):
        """
        Notes the recordings in the parts written by earlier attempts of the task, and removes unfinished parts.
        """
        from i6_core.lib.asr_results_db import ASRResultsDBReader

        self._db_task_id = task_id
        self._db_written, self._db_pending, self._db_pending_since = set(), [], None
        parts_dir = self._db_parts_dir(task_id)
        os.makedirs(parts_dir, exist_ok=True)
        for file in sorted(os.listdir(parts_dir)):
            path = os.path.join(parts_dir, file)
            if not file.endswith(".db"):
                os.remove(path)
                continue
            with ASRResultsDBReader(path) as reader:
                self._db_written.update(reader.recording_names())
        if self._db_written:
            print(f"{len(self._db_written)} recordings diarized by an earlier attempt", flush=True)

    def _add_db_recording(self, name: str, result: dict):
        """
        :param result: see `_result`; kept until the next part is written
        """
        import time

        self._db_pending.append((name, result))
        if self._db_pending_since is None:
            self._db_pending_since = time.monotonic()
        if (
            len(self._db_pending) >= self.part_max_recordings
            or time.monotonic() - self._db_pending_since >= self.part_max_seconds
        ):
            self._flush_db_part()

    def _flush_db_part(self):
        """
        Writes the pending recordings to a new part.
        """
        from i6_core.lib.asr_results_db import ASRResultsDBWriter

        if not self._db_pending:
            return
        parts_dir = self._db_parts_dir(self._db_task_id)
        path = os.path.join(parts_dir, f"part.{len(os.listdir(parts_dir)):06d}.db")
        assert not os.path.exists(path), path
        with _written_locally(path) as local_path, ASRResultsDBWriter(local_path, codec="none") as writer:
            for name, result in self._db_pending:
                writer.add_recording_arrays(name, **result)
        self._db_written.update(name for name, _ in self._db_pending)
        self._db_pending, self._db_pending_since = [], None

    def _merge_db_parts(self, task_id: int, shard: list[tuple[str, str]]):
        """
        Writes the DB and the corpus of the shard from the parts, the recordings in the order of the shard.
        """
        import i6_core.lib.corpus as libcorpus
        from i6_core.lib.asr_results_db import ASRResultsDBReader, ASRResultsDBWriter

        parts_dir = self._db_parts_dir(task_id)
        readers = [ASRResultsDBReader(os.path.join(parts_dir, file)) for file in sorted(os.listdir(parts_dir))]
        try:
            part_of = {name: reader for reader in readers for name in reader.recording_names()}
            missing = [name for name, _ in shard if name not in part_of]
            assert not missing, f"{len(missing)} recordings were not diarized, e.g. {missing[:3]}"
            audio_root = os.path.commonpath([os.path.dirname(os.path.abspath(f)) for _, f in shard])

            bliss_corpus = libcorpus.Corpus()
            bliss_corpus.name = self.corpus_name
            meta = {"job": type(self).__name__, "model": self.diarization_model}
            with (
                _written_locally(self.out_dbs[task_id].get_path()) as local_path,
                ASRResultsDBWriter(local_path, append=False, meta=meta, audio_root=audio_root) as writer,
            ):
                # one recording at a time: all of them may not fit into memory
                for name, audio_file in shard:
                    recording = part_of[name].get_recording_arrays(name)
                    writer.add_recording_arrays(
                        name,
                        recording.segments,
                        path=recording.path,
                        status=recording.status,
                        error=recording.error,
                        duration=recording.duration,
                        properties=recording.properties,
                    )
                    self._add_bliss_recording(bliss_corpus, recording, audio_file=audio_file)
        finally:
            for reader in readers:
                reader.close()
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
            segment.name = turn.name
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
            "model": self.diarization_model,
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
