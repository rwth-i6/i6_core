"""
An ASR results DB of :mod:`i6_core.lib.asr_results_db` collected in part files, so that a task writing it resumes
after an interruption with the recordings of the parts written so far.
"""

__all__ = ["ASRResultsDBParts", "written_locally"]

import contextlib
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from i6_core.lib.asr_results_db import ASRResultsDBReader, ASRResultsDBWriter


@contextlib.contextmanager
def written_locally(path: str) -> Iterator[str]:
    """
    SQLite on network file systems is slow and unsafe, see `ASRResultsDBWriter`.

    :return: a path on local storage whose file is moved to `path` if the context exits without error
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, os.path.basename(path))
        yield tmp_path
        shutil.move(tmp_path, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)


class ASRResultsDBParts:
    """
    Recordings added with `add` are kept until `flush` writes them to a new part file in `parts_dir`, which happens by
    itself once `max_recordings` recordings or `max_seconds` have accumulated. The parts are written on local storage
    and moved once complete; files of an interrupted attempt that are not parts are removed. `merge` writes the
    recordings of all parts to one DB.
    """

    def __init__(self, parts_dir: str, *, max_recordings: int = 1000, max_seconds: float = 600.0):
        """
        :param parts_dir: directory of the parts, created if missing
        :param max_recordings: recordings kept before they are written
        :param max_seconds: seconds after which the kept recordings are written
        """
        self.parts_dir = parts_dir
        self.max_recordings = max_recordings
        self.max_seconds = max_seconds
        self.written: set[str] = set()
        self._pending: list[tuple[str, dict[str, Any]]] = []
        self._pending_since: float | None = None

        os.makedirs(parts_dir, exist_ok=True)
        for file in sorted(os.listdir(parts_dir)):
            path = os.path.join(parts_dir, file)
            if not file.endswith(".db"):
                os.remove(path)
                continue
            with ASRResultsDBReader(path) as reader:
                self.written.update(reader.recording_names())
        if self.written:
            logging.info(f"{len(self.written)} recordings in the parts of an earlier attempt")

    def add(self, name: str, **recording: Any):
        """
        :param recording: keyword arguments of `ASRResultsDBWriter.add_recording_arrays`
        """
        self._pending.append((name, recording))
        if self._pending_since is None:
            self._pending_since = time.monotonic()
        if len(self._pending) >= self.max_recordings or time.monotonic() - self._pending_since >= self.max_seconds:
            self.flush()

    def flush(self):
        """
        Writes the kept recordings to a new part.
        """
        if not self._pending:
            return
        path = os.path.join(self.parts_dir, f"part.{len(os.listdir(self.parts_dir)):06d}.db")
        assert not os.path.exists(path), path
        with written_locally(path) as local_path, ASRResultsDBWriter(local_path, codec="none") as writer:
            for name, recording in self._pending:
                writer.add_recording_arrays(name, **recording)
        self.written.update(name for name, _ in self._pending)
        self._pending, self._pending_since = [], None

    def merge(self, path: str, names: Sequence[str], *, meta: Mapping[str, str] | None = None):
        """
        Writes the recordings of the parts to `path`, one at a time since all of them may not fit into memory.

        :param names: the recordings in the order to write them, all of them in the parts
        :param meta: meta data of the DB
        """
        parts = [os.path.join(self.parts_dir, file) for file in sorted(os.listdir(self.parts_dir))]
        readers = [ASRResultsDBReader(part) for part in parts]
        try:
            part_of = {}  # {recording name: reader of the part holding it}
            dirs = set()  # of the audio files, all absolute in the parts
            for reader in readers:
                for name, audio_path in reader.execute("SELECT name, path FROM recordings"):
                    part_of[name] = reader
                    if audio_path is not None:
                        dirs.add(os.path.dirname(audio_path))
            missing = [name for name in names if name not in part_of]
            assert not missing, f"{len(missing)} recordings are in no part, e.g. {missing[:3]}"
            audio_root = os.path.commonpath(sorted(dirs)) if dirs else None

            with (
                written_locally(path) as local_path,
                ASRResultsDBWriter(local_path, append=False, meta=meta, audio_root=audio_root) as writer,
            ):
                for name in names:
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
        finally:
            for reader in readers:
                reader.close()
