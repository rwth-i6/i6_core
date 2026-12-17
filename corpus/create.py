__all__ = ["AudioFilesToCorpusJob", "WriteCorpusJob"]

from collections import Counter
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


class AudioFilesToCorpusJob(Job):
    """
    Bliss corpus of one recording per audio file, named by the file name without extension and sorted by name.

    The audio files are not opened. The recordings have no segments, so the corpus is an intermediate one, not
    one to recognize directly: `i6_core.corpus.transform.AddSegmentPerChannelJob` adds the segments.
    """

    def __init__(self, *, audio_files: tk.Path | list[tk.Path], corpus_name: str):
        """
        :param audio_files: the audio files, or a text file (optionally gzipped) with one audio file path per line
        :param corpus_name: name of the corpus
        """
        self.audio_files = audio_files
        self.corpus_name = corpus_name

        self.out_corpus = self.output_path("corpus.xml.gz")

    def tasks(self):
        yield Task("run", mini_task=True)

    def _recordings(self) -> list[tuple[str, str]]:
        """
        :return: (name, audio file) per recording, sorted by name
        """
        if isinstance(self.audio_files, tk.Path):
            with uopen(self.audio_files, "rt") as f:
                audio_files = [line.strip() for line in f if line.strip()]
        else:
            # str(f) can be a node-local copy
            audio_files = [f.get_path() for f in self.audio_files]
        recordings = [(pathlib.Path(f).stem, f) for f in audio_files]
        duplicates = sorted(name for name, count in Counter(name for name, _ in recordings).items() if count > 1)
        assert not duplicates, f"audio file names are not unique: {duplicates[:10]}"
        return sorted(recordings)

    def run(self):
        c = libcorpus.Corpus()
        c.name = self.corpus_name
        for name, audio_file in self._recordings():
            # No segments here: their end would be the audio duration, and reading that means opening the files,
            # which may be corrupt. i6_core.corpus.transform.AddSegmentPerChannelJob adds the segments and
            # excludes the corrupt files.
            recording = libcorpus.Recording()
            recording.name = name
            recording.audio = audio_file
            c.add_recording(recording)
        c.dump(self.out_corpus.get_path())
