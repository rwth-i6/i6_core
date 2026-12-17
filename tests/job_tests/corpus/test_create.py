import gzip
import os
import tempfile

import pytest
from sisyphus import gs, setup_path, tk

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


def test_audio_files_to_corpus_cached_path(monkeypatch):
    monkeypatch.setattr(tk.Path, "cacheing_enabled", True)
    monkeypatch.setattr(gs, "file_caching", lambda path: "/node_local" + path)
    audio_file = Path("/a/x.wav", cached=True)
    assert str(audio_file) == "/node_local/a/x.wav"
    job = AudioFilesToCorpusJob(audio_files=[audio_file], corpus_name="test")
    assert job._recordings() == [("x", "/a/x.wav")]


def test_audio_files_to_corpus_special_characters():
    audio_file = "/a/interview \"final\" <1> & 'x'.wav"
    with tempfile.TemporaryDirectory() as tmpdir:
        job = AudioFilesToCorpusJob(audio_files=[Path(audio_file)], corpus_name='"test"')
        job.out_corpus = Path(os.path.join(tmpdir, "corpus.xml.gz"))
        job.run()

        c = libcorpus.Corpus()
        c.load(job.out_corpus.get_path())
        assert c.name == '"test"'
        assert [(r.name, r.audio) for r in c.all_recordings()] == [("interview \"final\" <1> & 'x'", audio_file)]
