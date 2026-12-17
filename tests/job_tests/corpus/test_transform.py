import faulthandler
import json
import logging
import os
import shutil
import signal
import tempfile
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import soundfile as sf
from sisyphus import setup_path, tk

from i6_core.corpus.transform import AddSegmentPerChannelJob, MergeCorporaJob, MergeStrategy
import i6_core.lib.audio as libaudio
import i6_core.lib.corpus as libcorpus


Path = setup_path(__package__)


@pytest.mark.skip(reason="Helper class only used in file.")
class _CorpusCreatorHelper:
    @staticmethod
    def _create_corpus_with_structure(corpus_dict: Dict[str, Any]) -> libcorpus.Corpus:
        """
        Creates a simple corpus from its definition in dictionary form.
        The dictionary can have the following keys and with the respective type:
        - "name": str
        - "recordings": list[Dict[str, Any]]: can have the following keys:
            - "name": str
            - "segments": list[str]
        - "subcorpora": list[Dict[str, Any]]: recursive definition of a corpus.

        :param corpus_dict: Definition of a corpus in dictionary form.
        :return: Corpus object defined by the corpus dictionary provided.
        """
        corpus = libcorpus.Corpus()
        corpus.name = corpus_dict["name"]
        for recording_dict in corpus_dict.get("recordings", []):
            recording = libcorpus.Recording()
            recording.name = recording_dict["name"]
            for segment_name in recording_dict.get("segments", []):
                segment = libcorpus.Segment()
                segment.name = segment_name
                segment.orth = ""
                recording.add_segment(segment)
            corpus.add_recording(recording)
        for subcorpus_dict in corpus_dict.get("subcorpora", []):
            corpus.add_subcorpus(_CorpusCreatorHelper._create_corpus_with_structure(subcorpus_dict))

        return corpus

    @staticmethod
    def _check_corpus_with_structure(corpus: libcorpus.Corpus, corpus_dict: Dict[str, Any]) -> bool:
        """
        Asserts that the corpus passed as parameter has the same structure as the simple corpus dictionary provided.

        :param corpus: Corpus for which to check the structure.
        :param corpus_dict: Expected corpus structure.
        :return: True if the corpus matches the given structure.
            Doesn't return False whenever the corpus structure doesn't match, but fails with an assertion.
        """
        # Check that the corpus name matches.
        assert corpus.name == corpus_dict["name"], (
            f"Corpus name ({corpus.name}) doesn't coincide with provided ({corpus_dict['name']})."
        )

        # Check that the recordings (and their internal segments) match.
        recordings_dicts = corpus_dict.get("recordings", [])
        assert len(corpus.recordings) == len(recordings_dicts), (
            f"Number of recordings in corpus ({len(corpus.recordings)}) not coinciding "
            f"with provided ({len(recordings_dicts)})."
        )
        for recording_dict in recordings_dicts:
            segments_from_dict = recording_dict.get("segments", [])

            # Get the recording with the same name.
            recordings_in_corpus_with_same_name = [
                r for r in corpus.top_level_recordings() if r.name == recording_dict["name"]
            ]
            found_recording = None
            for r in recordings_in_corpus_with_same_name:
                if sorted([segment.name for segment in r.segments]) == sorted(segments_from_dict):
                    found_recording = r
                    break
            assert found_recording, (
                f"No recording in {corpus.fullname()} found with the features provided by the user: {recording_dict}. "
            )

        # Recursively check that the subcorpora match.
        subcorpus_dicts = corpus_dict.get("subcorpora", [])
        for subcorpus_dict in subcorpus_dicts:
            matching_subcorpus = [sc for sc in corpus.top_level_subcorpora() if sc.name == subcorpus_dict["name"]]
            assert len(matching_subcorpus) <= 1, (
                f"There's more than one subcorpus matching for the subcorpus name {subcorpus_dict['name']}"
            )
            assert len(matching_subcorpus) != 0, (
                f"There's no subcorpus matching for the subcorpus name {subcorpus_dict['name']}"
            )
            _CorpusCreatorHelper._check_corpus_with_structure(matching_subcorpus[0], subcorpus_dict)

        return True


@pytest.mark.skip(reason="Helper function only used in file.")
def _create_non_overlapping_test_corpora(tmpdir: str) -> Tuple[Dict[str, Any], str, Dict[str, Any], str]:
    """
    Creates two corpus whose structures are the following:

    c1                  c2
        rec1                rec2
            seg10               seg13
    ------------------------------------------
        sc1                 sc2
            rec3                sc1
                seg1..2             rec4
            rec5                        seg2..3
                seg3..4

    :param tmpdir: Directory in which to dump the corpora. The corpus names will be "c1.xml.gz" and "c2.xml.gz".
    :return: Strings corresponding to the paths for the first and the second corpus, respectively.
    """
    # First corpus.
    c1_path = os.path.join(tmpdir, "c1.xml.gz")
    c1_structure = {
        "name": "c1",
        "recordings": [
            {"name": "rec1", "segments": ["seg10"]},
        ],
        "subcorpora": [
            {
                "name": "sc1",
                "recordings": [
                    {"name": "rec3", "segments": ["seg1", "seg2"]},
                    {"name": "rec5", "segments": ["seg3", "seg4"]},
                ],
            },
        ],
    }
    c1 = _CorpusCreatorHelper._create_corpus_with_structure(c1_structure)
    c1.dump(c1_path)

    # Second corpus.
    c2_path = os.path.join(tmpdir, "c2.xml.gz")
    c2_structure = {
        "name": "c2",
        "recordings": [
            {"name": "rec2", "segments": ["seg13"]},
        ],
        "subcorpora": [
            {
                "name": "sc2",
                "subcorpora": [
                    {
                        "name": "sc1",
                        "recordings": [{"name": "rec4", "segments": ["seg2", "seg3"]}],
                    }
                ],
            },
        ],
    }
    c2 = _CorpusCreatorHelper._create_corpus_with_structure(c2_structure)
    c2.dump(c2_path)

    return c1_structure, c1_path, c2_structure, c2_path


@pytest.mark.skip(reason="Helper function only used in file.")
def _create_overlapping_test_corpora(tmpdir: str) -> Tuple[Dict[str, Any], str, Dict[str, Any], str]:
    """
    Creates two corpus whose structures are the following:

    c1                  c2
        rec1                rec1
            seg10               seg13
    ------------------------------------------
        sc1                 sc1
            rec1                rec1
                seg1..2             seg3..5
            rec2
                seg3..4
    ------------------------------------------
        sc2                 sc2
            rec2
                seg5
            rec3
                seg6
                                sc1
                                    rec1
                                        seg1
    ------------------------------------------
                            sc3
                                rec1
                                    seg1
                                rec2

    :param tmpdir: Directory in which to dump the corpora. The corpus names will be "c1.xml.gz" and "c2.xml.gz".
    :return: Structures and paths (str) for the first and the second corpus, respectively.
    """
    # First corpus.
    c1_path = os.path.join(tmpdir, "c1.xml.gz")
    c1_structure = {
        "name": "c1",
        "recordings": [
            {"name": "rec1", "segments": ["seg10"]},
        ],
        "subcorpora": [
            {
                "name": "sc1",
                "recordings": [
                    {"name": "rec1", "segments": ["seg1", "seg2"]},
                    {"name": "rec2", "segments": ["seg3", "seg4"]},
                ],
            },
            {
                "name": "sc2",
                "recordings": [
                    {"name": "rec2", "segments": ["seg5"]},
                    {"name": "rec3", "segments": ["seg6"]},
                ],
            },
        ],
    }
    c1 = _CorpusCreatorHelper._create_corpus_with_structure(c1_structure)
    c1.dump(c1_path)

    # Second corpus.
    c2_path = os.path.join(tmpdir, "c2.xml.gz")
    c2_structure = {
        "name": "c2",
        "recordings": [
            {"name": "rec1", "segments": ["seg13"]},
        ],
        "subcorpora": [
            {"name": "sc1", "recordings": [{"name": "rec1", "segments": ["seg3", "seg4", "seg5"]}]},
            {
                "name": "sc2",
                "subcorpora": [
                    {
                        "name": "sc1",
                        "recordings": [{"name": "rec1", "segments": ["seg1"]}],
                    }
                ],
            },
            {
                "name": "sc3",
                "recordings": [
                    {"name": "rec1", "segments": ["seg1"]},
                    {"name": "rec2"},
                ],
            },
        ],
    }
    c2 = _CorpusCreatorHelper._create_corpus_with_structure(c2_structure)
    c2.dump(c2_path)

    return c1_structure, c1_path, c2_structure, c2_path


def test_merge_corpora_job_merge_recursive():
    """
    Merges two hardcoded corpora with the `MergeStrategy.MERGE_RECURSIVE`. The expected output structure is:

    custom_name_for_merged_corpus
        rec1
            seg10
            seg13
        sc1
            rec1
                seg1..5
            rec2
                seg3..4
        sc2
            rec2
                seg5
            rec3
                seg6
            sc1
                rec1
                    seg1
        sc3
            rec1
                seg1
            rec2

    Some notes about the expected output:
    `MergeStrategy.MERGE_RECURSIVE` only extends the segment list of the recordings.
    - The nested subcorpus sc2/sc1 shouldn't be merged with the main subcorpus sc1.
    Moreover, its recording sc2/sc1/rec1 shouldn't be merged with neither rec1 nor sc1/rec1.
    `MergeStrategy.MERGE_RECURSIVE` only takes into consideration the top level subcorpora.
    - It's intended that sc3/rec2 doesn't have any segments.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        _, c1_path, _, c2_path = _create_overlapping_test_corpora(tmpdir)

        # Merge the first and second corpora.
        merged_corpus_path = os.path.join(tmpdir, "merged_corpus.xml.gz")
        merge_corpora_job = MergeCorporaJob(
            bliss_corpora=[Path(c1_path), Path(c2_path)],
            name="custom_name_for_merged_corpus",
            merge_strategy=MergeStrategy.MERGE_RECURSIVE,
        )
        merge_corpora_job.out_merged_corpus = Path(merged_corpus_path)
        merge_corpora_job.run()

        merged_corpus = libcorpus.Corpus()
        merged_corpus.load(merged_corpus_path)
        expected_merged_corpus_structure = {
            "name": "custom_name_for_merged_corpus",
            "recordings": [
                {"name": "rec1", "segments": ["seg10", "seg13"]},
            ],
            "subcorpora": [
                {
                    "name": "sc1",
                    "recordings": [
                        {"name": "rec1", "segments": ["seg1", "seg2", "seg3", "seg4", "seg5"]},
                        {"name": "rec2", "segments": ["seg3", "seg4"]},
                    ],
                },
                {
                    "name": "sc2",
                    "recordings": [
                        {"name": "rec2", "segments": ["seg5"]},
                        {"name": "rec3", "segments": ["seg6"]},
                    ],
                    "subcorpora": [
                        {
                            "name": "sc1",
                            "recordings": [{"name": "rec1", "segments": ["seg1"]}],
                        }
                    ],
                },
                {
                    "name": "sc3",
                    "recordings": [
                        {"name": "rec1", "segments": ["seg1"]},
                        {"name": "rec2"},
                    ],
                },
            ],
        }
        _CorpusCreatorHelper._check_corpus_with_structure(merged_corpus, expected_merged_corpus_structure)


def test_merge_corpora_job_merge_subcorpora():
    """
    Merges two hardcoded corpora with the `MergeStrategy.SUBCORPORA`. The expected output structure is the following:

    custom_name_for_merged_corpus
        <c1 as subcorpus>
        <c2 as subcorpus>
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        c1_structure, c1_path, c2_structure, c2_path = _create_overlapping_test_corpora(tmpdir)

        # Merge the first and second corpora.
        merged_corpus_path = os.path.join(tmpdir, "merged_corpus.xml.gz")
        merge_corpora_job = MergeCorporaJob(
            bliss_corpora=[Path(c1_path), Path(c2_path)],
            name="custom_name_for_merged_corpus",
            merge_strategy=MergeStrategy.SUBCORPORA,
        )
        merge_corpora_job.out_merged_corpus = Path(merged_corpus_path)
        merge_corpora_job.run()

        merged_corpus = libcorpus.Corpus()
        merged_corpus.load(merged_corpus_path)
        expected_merged_corpus_structure = {
            "name": "custom_name_for_merged_corpus",
            "subcorpora": [
                c1_structure,
                c2_structure,
            ],
        }
        _CorpusCreatorHelper._check_corpus_with_structure(merged_corpus, expected_merged_corpus_structure)


def test_merge_corpora_job_merge_flat():
    """
    Merges two hardcoded corpora with the `MergeStrategy.FLAT`. The expected output structure is the following:

    custom_name_for_merged_corpus
        rec1
            seg10
        rec2
            seg13
        rec3
            seg1..2
        rec4
            seg2..3
        rec5
            seg3..4
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        _, c1_path, _, c2_path = _create_non_overlapping_test_corpora(tmpdir)

        # Merge the first and second corpora.
        merged_corpus_path = os.path.join(tmpdir, "merged_corpus.xml.gz")
        merge_corpora_job = MergeCorporaJob(
            bliss_corpora=[Path(c1_path), Path(c2_path)],
            name="custom_name_for_merged_corpus",
            merge_strategy=MergeStrategy.FLAT,
        )
        merge_corpora_job.out_merged_corpus = Path(merged_corpus_path)
        merge_corpora_job.run()

        merged_corpus = libcorpus.Corpus()
        merged_corpus.load(merged_corpus_path)
        expected_merged_corpus_structure = {
            "name": "custom_name_for_merged_corpus",
            "recordings": [
                {"name": "rec1", "segments": ["seg10"]},
                {"name": "rec2", "segments": ["seg13"]},
                {"name": "rec3", "segments": ["seg1", "seg2"]},
                {"name": "rec4", "segments": ["seg2", "seg3"]},
                {"name": "rec5", "segments": ["seg3", "seg4"]},
            ],
        }
        _CorpusCreatorHelper._check_corpus_with_structure(merged_corpus, expected_merged_corpus_structure)


def test_merge_corpora_job_merge_concatenate():
    """
    Merges two hardcoded corpora with the `MergeStrategy.CONCATENATE`. The expected output structure is the following:

    custom_name_for_merged_corpus
        <c1 as subcorpus>
        <c2 as subcorpus>
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        c1_structure, c1_path, c2_structure, c2_path = _create_non_overlapping_test_corpora(tmpdir)

        # Merge the first and second corpora.
        merged_corpus_path = os.path.join(tmpdir, "merged_corpus.xml.gz")
        merge_corpora_job = MergeCorporaJob(
            bliss_corpora=[Path(c1_path), Path(c2_path)],
            name="custom_name_for_merged_corpus",
            merge_strategy=MergeStrategy.CONCATENATE,
        )
        merge_corpora_job.out_merged_corpus = Path(merged_corpus_path)
        merge_corpora_job.run()

        merged_corpus = libcorpus.Corpus()
        merged_corpus.load(merged_corpus_path)
        expected_merged_corpus_structure = {
            "name": "custom_name_for_merged_corpus",
            "recordings": [
                {"name": "rec1", "segments": ["seg10"]},
                {"name": "rec2", "segments": ["seg13"]},
            ],
            "subcorpora": c1_structure["subcorpora"] + c2_structure["subcorpora"],
        }
        print(expected_merged_corpus_structure)
        _CorpusCreatorHelper._check_corpus_with_structure(merged_corpus, expected_merged_corpus_structure)


SAMPLE_RATE = 16000


@pytest.fixture
def audio_dir(tmp_path):
    """
    Directory with one wav file per case of `AddSegmentPerChannelJob`.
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
    for name, wav in audio.items():
        sf.write(tmp_path / f"{name}.wav", wav, SAMPLE_RATE, subtype="FLOAT")
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    (tmp_path / "zero_bytes.wav").write_bytes(b"")
    try:
        libaudio.audio_info(str(tmp_path / "mono.wav"))
        libaudio.decode_audio(str(tmp_path / "mono.wav"), sample_rate=SAMPLE_RATE, max_seconds=1.0)
    except Exception:
        pytest.skip("neither torchcodec nor the ffmpeg CLI can decode audio")
    return tmp_path


def _add_segment_per_channel_job(audio_dir, names, *, subcorpus_names=(), with_segments=False, num_workers=2):
    def add_recordings(c, names):
        for name in names:
            recording = libcorpus.Recording()
            recording.name = name
            recording.audio = str(audio_dir / f"{name}.wav")
            if with_segments:
                segment = libcorpus.Segment(start=0.0, end=1.0)
                segment.name = "1"
                recording.add_segment(segment)
            c.add_recording(recording)

    c = libcorpus.Corpus()
    c.name = "test"
    add_recordings(c, names)
    if subcorpus_names:
        sub = libcorpus.Corpus()
        sub.name = "sub"
        add_recordings(sub, subcorpus_names)
        c.add_subcorpus(sub)
    c.dump(str(audio_dir / "in.xml.gz"))

    job = AddSegmentPerChannelJob(corpus=Path(str(audio_dir / "in.xml.gz")))
    job.rqmt["cpu"] = num_workers
    job.out_corpus = Path(str(audio_dir / "out.xml.gz"))
    job.out_summary = Path(str(audio_dir / "summary.json"))
    return job


def _run_add_segment_per_channel_job(job):
    """
    :return: {recording fullname: tracks}, and the summary
    """
    job.run()
    c = libcorpus.Corpus()
    c.load(job.out_corpus.get_path())
    for r in c.all_recordings():
        assert [s.name for s in r.segments] == [str(i + 1) for i in range(len(r.segments))]
        assert all(s.start == 0.0 and s.end == pytest.approx(2.0, abs=1e-3) for s in r.segments)
    with open(job.out_summary.get_path()) as f:
        summary = json.load(f)
    return {r.fullname(): [s.track for s in r.segments] for r in c.all_recordings()}, summary


@pytest.mark.parametrize("decoder", ["default", "ffmpeg"])
def test_add_segment_per_channel(audio_dir, monkeypatch, decoder):
    if decoder == "ffmpeg":
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            pytest.skip("no ffmpeg CLI")
        monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: None)

    # not sorted, the order is kept
    job = _add_segment_per_channel_job(
        audio_dir,
        ["stereo", "broken", "copies", "zero_bytes", "mono"],
        subcorpus_names=["silent_left", "empty"],
    )
    tracks, summary = _run_add_segment_per_channel_job(job)
    assert list(tracks.items()) == [
        ("test/stereo", [0, 1]),
        ("test/copies", [0]),
        ("test/mono", [0]),
        ("test/sub/silent_left", [1]),
    ]
    assert summary["recordings"] == 4
    assert summary["hours"] == pytest.approx(4 * 2.0 / 3600, rel=1e-3)
    assert summary["tracks"] == {"1ch_1tracks": 1, "2ch_1tracks": 2, "2ch_2tracks": 1}
    assert [e["name"] for e in summary["unreadable"]] == ["broken", "zero_bytes"]
    assert all(e["error"] and e["audio"] == str(audio_dir / f"{e['name']}.wav") for e in summary["unreadable"])
    assert summary["empty"] == [{"name": "empty", "audio": str(audio_dir / "empty.wav")}]


def test_add_segment_per_channel_existing_segments(audio_dir):
    job = _add_segment_per_channel_job(audio_dir, ["mono"], with_segments=True)
    with pytest.raises(AssertionError, match="already has segments"):
        job.run()


def test_add_segment_per_channel_missing_file(audio_dir):
    job = _add_segment_per_channel_job(audio_dir, ["mono", "missing", "stereo"])
    with pytest.raises(RuntimeError, match="probing failed at .*missing.wav"):
        job.run()


def test_add_segment_per_channel_no_usable_file(audio_dir):
    job = _add_segment_per_channel_job(audio_dir, ["broken", "empty"])
    with pytest.raises(AssertionError, match="no audio file could be decoded"):
        job.run()
    with open(job.out_summary.get_path()) as f:
        summary = json.load(f)
    assert summary["recordings"] == 0
    assert len(summary["unreadable"]) == len(summary["empty"]) == 1


def _kill_at(monkeypatch, names, signum):
    """
    Lets `audio_info` kill its own process for some files. The forked worker inherits this.
    """
    audio_info = libaudio.audio_info

    def audio_info_or_die(audio_file):
        if os.path.basename(audio_file) in [f"{name}.wav" for name in names]:
            faulthandler.disable()  # enabled by pytest, would dump the stack
            os.kill(os.getpid(), signum)
        return audio_info(audio_file)

    monkeypatch.setattr(libaudio, "audio_info", audio_info_or_die)


@pytest.mark.parametrize("num_workers", [1, 2, 8])
def test_add_segment_per_channel_decoder_crash(audio_dir, monkeypatch, num_workers):
    _kill_at(monkeypatch, ["mono", "copies", "silent_left"], signal.SIGSEGV)  # first, middle and last
    job = _add_segment_per_channel_job(audio_dir, ["mono", "stereo", "copies", "silent_left"], num_workers=num_workers)
    tracks, summary = _run_add_segment_per_channel_job(job)
    assert tracks == {"test/stereo": [0, 1]}
    assert [e["name"] for e in summary["unreadable"]] == ["mono", "copies", "silent_left"]
    assert all(e["error"] == "decoder crashed with SIGSEGV" for e in summary["unreadable"])


def test_probe_files_order_and_crashes(monkeypatch):
    """
    Many files and several crashes per worker: each result belongs to its file.
    """
    import i6_core.corpus.transform as transform

    def probe(audio_file):
        i = int(audio_file)
        if i % 7 == 0:
            faulthandler.disable()
            os.kill(os.getpid(), signal.SIGSEGV)
        return float(i), 1, [0]

    monkeypatch.setattr(transform, "_init_probe_worker", lambda log_decoder: None)
    monkeypatch.setattr(transform, "_probe_tracks", probe)
    for num_files in (0, 1, 100):
        for num_workers in (1, 3, 8):
            assert transform._probe_files([str(i) for i in range(num_files)], num_workers=num_workers) == [
                "decoder crashed with SIGSEGV" if i % 7 == 0 else (float(i), 1, [0]) for i in range(num_files)
            ]


def test_add_segment_per_channel_killed(audio_dir, monkeypatch):
    _kill_at(monkeypatch, ["stereo"], signal.SIGKILL)
    job = _add_segment_per_channel_job(audio_dir, ["mono", "stereo"])
    with pytest.raises(RuntimeError, match="probing failed at .*stereo.wav, exit code -9"):
        job.run()


@pytest.mark.parametrize("failure", ["error", "no_samples"])
def test_add_segment_per_channel_broken_audio(audio_dir, monkeypatch, failure):
    """
    Good header, but the audio cannot be decoded.
    """
    decode_audio_windows = libaudio.decode_audio_windows

    def broken_decode(audio_file, **kwargs):
        wav, duration = decode_audio_windows(audio_file, **kwargs)
        if os.path.basename(audio_file) == "copies.wav":
            return wav, duration
        if failure == "error":
            raise RuntimeError("cannot decode")
        return wav[:0], duration

    monkeypatch.setattr(libaudio, "decode_audio_windows", broken_decode)
    tracks, summary = _run_add_segment_per_channel_job(
        _add_segment_per_channel_job(audio_dir, ["mono", "stereo", "copies"])
    )
    assert tracks == {"test/copies": [0]}
    assert [e["name"] for e in summary["unreadable"]] == ["mono", "stereo"]


def test_probe_worker_decoder_warning(monkeypatch, caplog):
    from i6_core.corpus.transform import _init_probe_worker

    monkeypatch.setattr(libaudio, "_torchcodec_audio_decoder", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")
    with caplog.at_level(logging.WARNING):
        _init_probe_worker(log_decoder=False)
        assert not caplog.records
        _init_probe_worker(log_decoder=True)
    assert len(caplog.records) == 1
    assert "ffmpeg command line" in caplog.text

    monkeypatch.setattr(shutil, "which", lambda tool: None)
    with pytest.raises(RuntimeError, match="ffmpeg and ffprobe not found"):
        _init_probe_worker(log_decoder=True)
