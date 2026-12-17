import gzip
import os
import tempfile

import pytest
from sisyphus import setup_path

from i6_core.corpus.create import AudioFilesToCorpusJob
import i6_core.lib.corpus as libcorpus

Path = setup_path(__package__)


@pytest.mark.parametrize("as_list", [False, True])
def test_audio_files_to_corpus(as_list: bool):
    files = ["/nonexistent/b.wav", "/nonexistent/sub/a.flac", "/nonexistent/c.mp3"]  # never opened
    with tempfile.TemporaryDirectory() as tmpdir:
        if as_list:
            audio_files = [Path(f) for f in files]
        else:
            audio_files = Path(os.path.join(tmpdir, "audio.txt.gz"))
            with gzip.open(audio_files.get_path(), "wt") as f:
                f.write("".join(f"{audio_file}\n" for audio_file in files))

        job = AudioFilesToCorpusJob(audio_files=audio_files, corpus_name="test")
        job.out_corpus = Path(os.path.join(tmpdir, "corpus.xml.gz"))
        job.run()

        c = libcorpus.Corpus()
        c.load(job.out_corpus.get_path())
        assert c.name == "test"
        assert [(r.name, r.audio) for r in c.all_recordings()] == [
            ("a", "/nonexistent/sub/a.flac"),
            ("b", "/nonexistent/b.wav"),
            ("c", "/nonexistent/c.mp3"),
        ]
        assert not list(c.segments())


def test_audio_files_to_corpus_duplicate_names():
    job = AudioFilesToCorpusJob(audio_files=[Path("/a/x.wav"), Path("/b/x.flac")], corpus_name="test")
    with pytest.raises(AssertionError, match=r"not unique: \['x'\]"):
        job._recordings()
