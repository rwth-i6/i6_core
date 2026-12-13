import gzip
import json
import os
import tempfile

import numpy as np
import pytest
import soundfile as sf
from sisyphus import setup_path

from i6_core.corpus.create import AudioFilesToCorpusJob
import i6_core.lib.corpus as libcorpus

Path = setup_path(__package__)

SAMPLE_RATE = 16000


def _can_decode(audio_file: str) -> bool:
    from i6_core.lib.audio import audio_info, decode_audio

    try:
        audio_info(audio_file)
        decode_audio(audio_file, sample_rate=SAMPLE_RATE, max_seconds=1.0)
    except Exception:
        return False
    return True


def _write_files(tmpdir: str) -> dict[str, str]:
    """
    :return: {name: audio file}
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(scale=0.1, size=(2 * SAMPLE_RATE, 2)).astype(np.float32)
    audio = {
        "mono": noise[:, :1],
        "copies": np.repeat(noise[:, :1], 2, axis=1),
        "stereo": noise,
        "silent_left": np.stack([np.zeros_like(noise[:, 0]), noise[:, 0]], axis=1),
        "empty": noise[:0],
    }
    files = {}
    for name, wav in audio.items():
        files[name] = os.path.join(tmpdir, f"{name}.wav")
        sf.write(files[name], wav, SAMPLE_RATE, subtype="FLOAT")
    files["broken"] = os.path.join(tmpdir, "broken.wav")
    with open(files["broken"], "wb") as f:
        f.write(b"not audio")
    return files


@pytest.mark.parametrize("as_list", [False, True])
def test_audio_files_to_corpus(as_list: bool):
    with tempfile.TemporaryDirectory() as tmpdir:
        files = _write_files(tmpdir)
        if not _can_decode(files["mono"]):
            pytest.skip("neither torchcodec nor the ffmpeg CLI can decode audio")
        if as_list:
            audio_files = [Path(f) for f in files.values()]
        else:
            audio_files = Path(os.path.join(tmpdir, "audio.txt.gz"))
            with gzip.open(audio_files.get_path(), "wt") as f:
                f.write("".join(f"{audio_file}\n" for audio_file in files.values()))

        job = AudioFilesToCorpusJob(audio_files=audio_files, corpus_name="test")
        job.rqmt["cpu"] = 2
        job.out_corpus = Path(os.path.join(tmpdir, "corpus.xml.gz"))
        job.out_summary = Path(os.path.join(tmpdir, "summary.json"))
        job.run()

        c = libcorpus.Corpus()
        c.load(job.out_corpus.get_path())
        tracks = {r.name: [(s.name, s.track) for s in r.segments] for r in c.all_recordings()}
        assert tracks == {
            "copies": [("1", 0)],
            "mono": [("1", 0)],
            "silent_left": [("1", 1)],
            "stereo": [("1", 0), ("2", 1)],
        }
        for r in c.all_recordings():
            assert r.audio == files[r.name]
            assert all(s.start == 0.0 and s.end == pytest.approx(2.0, abs=1e-3) for s in r.segments)

        with open(job.out_summary.get_path()) as f:
            summary = json.load(f)
        assert summary["recordings"] == 4
        assert summary["tracks"] == {"1ch_1tracks": 1, "2ch_1tracks": 2, "2ch_2tracks": 1}
        assert [e["name"] for e in summary["empty"]] == ["empty"]
        assert [e["name"] for e in summary["unreadable"]] == ["broken"]


def test_audio_files_to_corpus_duplicate_names():
    job = AudioFilesToCorpusJob(audio_files=[Path("/a/x.wav"), Path("/b/x.flac")], corpus_name="test")
    with pytest.raises(AssertionError, match=r"not unique: \['x'\]"):
        job._recordings()
