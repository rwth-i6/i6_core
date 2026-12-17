__all__ = [
    "ReplaceTranscriptionFromCtmJob",
    "AddCacheToCorpusJob",
    "CompressCorpusJob",
    "MergeCorporaJob",
    "MergeStrategy",
    "MergeCorpusSegmentsAndAudioJob",
    "ShiftCorpusSegmentStartJob",
    "ApplyLexiconToCorpusJob",
    "MapRecordingsJob",
    "IntegrateContextIntoOrthJob",
    "AddSegmentPerChannelJob",
]

import bisect
import collections
import enum
import json
import logging
import math
import multiprocessing
import multiprocessing.connection
import os
import shutil
import signal
from typing import Callable, Dict
import wave
import xml.etree.cElementTree as ET

from i6_core.lib import corpus, lexicon
from i6_core.util import uopen

from sisyphus import *

Path = setup_path(__package__)


class ReplaceTranscriptionFromCtmJob(Job):
    def __init__(self, bliss_corpus, ctm_path, remove_empty_segments=True):
        self.set_vis_name("Replace Transcription from CTM file")

        self.bliss_corpus = bliss_corpus
        self.ctm_path = ctm_path
        self.remove_empty_segments = remove_empty_segments

        gzip_output = tk.uncached_path(bliss_corpus).endswith(".gz")
        self.output_corpus_path = self.output_path("corpus.xml" + (".gz" if gzip_output else ""), cached=True)

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        transcriptions = collections.defaultdict(list)
        with open(tk.uncached_path(self.ctm_path), "rt") as f:
            for line in f:
                if line.startswith(";;"):
                    continue

                fields = line.split()
                if 5 <= len(fields) <= 6:
                    recording = fields[0]
                    start = float(fields[2])
                    word = fields[4]
                    transcriptions[recording].append((start, word))

        for recording, times_and_words in transcriptions.items():
            times_and_words.sort()

        corpus_path = tk.uncached_path(self.bliss_corpus)
        c = corpus.Corpus()
        c.load(corpus_path)

        recordings_to_delete = []

        for recording in c.all_recordings():
            times = [s[0] for s in transcriptions[recording.name]]
            words = [s[1] for s in transcriptions[recording.name]]

            if len(words) == 0 and self.remove_empty_segments:
                recordings_to_delete = recording
                continue

            segments_to_delete = []
            for idx, segment in enumerate(recording.segments):
                left_idx = bisect.bisect_left(times, segment.start)
                right_idx = bisect.bisect_left(times, segment.end)

                if left_idx == right_idx and self.remove_empty_segments:
                    segments_to_delete.append(idx)
                    continue

                segment.orth = " ".join(words[left_idx:right_idx]).replace("&", "&amp;")

            for sidx in reversed(segments_to_delete):
                del recording.segments[sidx]

        c.dump(self.output_corpus_path.get_path())


class AddCacheToCorpusJob(Job):
    """
    Adds cache manager call to all audio paths in a corpus file
    :param Path bliss_corpus: bliss corpora file path
    """

    def __init__(self, bliss_corpus):
        self.bliss_corpus = bliss_corpus
        self.cached_corpus = self.output_path("corpus.xml.gz")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        c = corpus.Corpus()
        c.load(tk.uncached_path(self.bliss_corpus))
        for recording in c.all_recordings():
            recording.audio = gs.file_caching(recording.audio)
        c.dump(tk.uncached_path(self.cached_corpus))


class CompressCorpusJob(Job):
    """
    Compresses a corpus by concatenating audio files and using a compression codec.
    Does currently not support corpora with subcorpora, files need to be .wav
    :param Path bliss_corpus: path to an xml corpus file with wave recordings
    :param str format: supported file formats, currently limited to mp3
    :param str bitrate: bitrate as string, e.g. '32k' or '192k', can also be an integer e.g. 192000
    :param int max_num_splits: maximum number of resulting audio files.
    """

    def __init__(self, bliss_corpus, format="mp3", bitrate="32k", max_num_splits=15):
        self.bliss_corpus = bliss_corpus
        self.num_splits = max_num_splits
        self.format = format
        self.bitrate = str(bitrate)

        assert bitrate[-1] == "k" or len(bitrate) >= 4, "your bitrate seems to low %s"
        assert format in ["mp3", "wav", "ogg"], "untested format %s" % format

        self.compressed_corpus = self.output_path("corpus.xml.gz")
        self.segment_map = self.output_path("segment_map.xml.gz")
        self.audio_folder = self.output_path("audio", directory=True)

        self.rqmt = {"time": 16, "mem": 8, "cpu": 1}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path())

        assert len(c.subcorpora) == 0, "CompressCorpus is not working for corpus files containing subcorpora"

        # for each recording, extract duration
        total_duration = self.add_duration_to_recordings(c)

        # print useful information
        logging.info(f"corpus name {c.name}")
        logging.info(f"number of recordings: {len(c.recordings)}")
        logging.info(f"total duration: {total_duration} sec")

        # determine split
        split_duration = total_duration / float(self.num_splits)
        logging.info(f"split duration: {split_duration} sec")

        # create new compressed corpus file
        cc = corpus.Corpus()
        cc.name = c.name
        cc.speaker_name = c.speaker_name
        cc.speakers = c.speakers
        cc.default_speaker = c.default_speaker

        sm = corpus.SegmentMap()

        # temporary store of recordings
        split_recordings = []
        current_duration = 0
        current_split_index = 0

        # segment count for verification
        segment_count = 0

        for i, recording in enumerate(c.recordings):
            # append recording and its duration to the l
            split_recordings.append(recording)
            current_duration += recording.duration

            # now we have all recordings in the duration for a single file or it is the last recording
            if current_duration > split_duration or i + 1 == len(c.recordings):
                new_recording_element = corpus.Recording()

                split_name = "split_%i" % current_split_index
                logging.info(f"storing split {split_name} with duration {current_duration}")

                new_recording_element.name = split_name
                output_path = os.path.join(self.audio_folder.get_path(), f"{split_name}.{self.format}")
                new_recording_element.audio = output_path
                current_timestamp = 0

                # store all audio paths that are to be concatenated for a split
                ffmpeg_inputs = []

                for split_recording in split_recordings:
                    recording_name = split_recording.name
                    for j, segment in enumerate(split_recording.segments):
                        # update the segment times based on the current time
                        segment.start = float(segment.start) + current_timestamp

                        # segment ends can be inf, use the duration of the recording in that case
                        if segment.end == "inf":
                            segment.end = split_recording.duration + current_timestamp
                        else:
                            segment.end = float(segment.end) + current_timestamp

                        # add segment keymap entry
                        sm_entry = corpus.SegmentMapItem()
                        # add original name to key
                        sm_entry.key = "/".join([c.name, recording_name, segment.name])

                        # if a segment has no name, use a 1-based index
                        # of the form corpus_name/split_i/original_recording_name#segment_j
                        # otherwise create entries in the form corpus_name/split_i/original_recording_name#segment_name
                        if segment.name is None:
                            segment.name = recording_name + "#" + str(j + 1)
                        else:
                            segment.name = recording_name + "#" + segment.name

                        # add new name as segment map value
                        sm_entry.value = "/".join([c.name, split_name, segment.name])
                        sm.map_entries.append(sm_entry)

                        new_recording_element.segments.append(segment)
                        segment_count += 1

                    # update the time stamp with the recording length and add to ffmpeg merge list
                    current_timestamp += split_recording.duration
                    ffmpeg_inputs.append(split_recording.audio)

                # run ffmpeg and add the new recording
                self.run_ffmpeg(ffmpeg_inputs, output_path)
                cc.add_recording(new_recording_element)

                # reset variables
                current_split_index += 1
                split_recordings = []
                current_duration = 0

        logging.info(f"segment count: {segment_count}")
        cc.dump(tk.uncached_path(self.compressed_corpus))

        sm.dump(tk.uncached_path(self.segment_map))

    def add_duration_to_recordings(self, c):
        """
        open each recording, extract the duration and add the duration to the recording object
        # TODO: this is a lengthy operation, but so far there was no alternative...
        :param corpus.Corpus c:
        :return:
        """
        total_duration = 0
        for recording in c.recordings:
            audio_path = recording.audio
            assert audio_path.endswith(".wav"), "compress corpus can only operate on .wav files"
            wave_header = wave.open(open(audio_path, "rb"))
            duration = float(wave_header.getnframes()) / float(wave_header.getframerate())
            recording.duration = duration
            total_duration += duration

        return total_duration

    def run_ffmpeg(self, ffmpeg_inputs, output_path):
        # run ffmpeg
        with open("filelist.txt", "w") as command_file:
            command_file.write(" ".join(["file '%s'\n" % f for f in ffmpeg_inputs]))

        if self.format == "wav":
            self.sh("ffmpeg -f concat -safe 0 -i filelist.txt '%s'" % output_path)
        else:
            self.sh("ffmpeg -f concat -safe 0 -i filelist.txt -b:a '%s' '%s'" % (self.bitrate, output_path))

    def info(self):
        """
        read the log.run file to extract the current status of the compression job
        :return:
        """
        basepath = self._sis_path()
        if os.path.isfile(os.path.join(basepath, "/log.run.1")):
            info_str = self.sh(
                "cat " + basepath + '/log.run.1| grep -o "split_[0-9]*" | tail -n 1 | grep -o "[0-9]*" ',
                capture_output=True,
                sis_quiet=True,
                except_return_codes=(
                    141,
                    1,
                ),
            )
            if len(info_str) == 0:
                info_str = "0"
            return "split " + str(info_str).strip() + " / " + str(self.num_splits)
        return None


class MergeStrategy(enum.Enum):
    SUBCORPORA = 0  # Merge as subcorpora of a common corpus.
    FLAT = 1  # Flatten corpus structure by ignoring subcorpora.
    CONCATENATE = 2  # Concatenate all subcorpora, recordings and speakers.
    MERGE_RECURSIVE = 3  # Merge recordings and subcorpora with the same name.


class MergeCorporaJob(Job):
    """
    Merges Bliss Corpora files into a single file as subcorpora or flat
    """

    def __init__(self, bliss_corpora, name, merge_strategy=MergeStrategy.SUBCORPORA):
        """
        :param Iterable[Path] bliss_corpora: any iterable of bliss corpora file paths to merge
        :param str name: name of the new corpus (subcorpora will keep the original names)
        :param MergeStrategy merge_strategy: how the corpora should be merged, e.g. as subcorpora or flat
        """
        self.bliss_corpora = bliss_corpora
        self.name = name
        self.merge_strategy = merge_strategy

        self.out_merged_corpus = self.output_path("merged.xml.gz")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        merged_corpus = corpus.Corpus()
        merged_corpus.name = self.name
        for corpus_path in self.bliss_corpora:
            c = corpus.Corpus()
            c.load(tk.uncached_path(corpus_path))
            if self.merge_strategy == MergeStrategy.SUBCORPORA:
                merged_corpus.add_subcorpus(c)
            elif self.merge_strategy == MergeStrategy.FLAT:
                for rec in c.all_recordings():
                    merged_corpus.add_recording(rec)
                merged_corpus.speakers.update(c.speakers)
            elif self.merge_strategy == MergeStrategy.CONCATENATE:
                for subcorpus in c.top_level_subcorpora():
                    merged_corpus.add_subcorpus(subcorpus)
                for rec in c.top_level_recordings():
                    merged_corpus.add_recording(rec)
                for speaker in c.top_level_speakers():
                    merged_corpus.add_speaker(speaker)
            elif self.merge_strategy == MergeStrategy.MERGE_RECURSIVE:
                merged_corpus = MergeCorporaJob.merge_corpora(merged_corpus, c)
            else:
                assert False, "invalid merge strategy"

        merged_corpus.dump(self.out_merged_corpus.get_path())

    @staticmethod
    def merge_corpora(base: corpus.Corpus, to_add: corpus.Corpus) -> corpus.Corpus:
        """
        Merges a given base corpus with another corpus.

        :param base: Base corpus.
        :param to_add: Corpus to be merged into :param:`base`.
        :return: Merged corpus.
        """
        # Merge speakers.
        base_spk = {spk.name: spk for spk in base.top_level_speakers()}
        to_add_spk = {spk.name: spk for spk in to_add.top_level_speakers()}
        for name, spk in to_add_spk.items():
            if name in base_spk:
                assert spk.__dict__ == base_spk[name].__dict__, (
                    f"Found same speaker {name} with different attributes in the base/to be added corpus.\n"
                    f"Speaker attributes (base corpus): {base_spk[name]}.\n"
                    f"Speaker attributes (corpus to be added): {spk}."
                )
            else:
                base.add_speaker(spk)

        # Merge recordings.
        base_rec = {rec.name: rec for rec in base.top_level_recordings()}
        add_rec = {rec.name: rec for rec in to_add.top_level_recordings()}
        for name, rec in add_rec.items():
            if name in base_rec:
                MergeCorporaJob.merge_recordings(base_rec[name], rec)
            else:
                base.add_recording(rec)

        # Merge subcorpora.
        base_sc = {sc.name: sc for sc in base.top_level_subcorpora()}
        add_sc = {sc.name: sc for sc in to_add.top_level_subcorpora()}
        for name, sc in add_sc.items():
            if name in base_sc:
                MergeCorporaJob.merge_corpora(base_sc[name], sc)
            else:
                base.add_subcorpus(sc)

        return base

    @staticmethod
    def merge_recordings(base: corpus.Recording, to_add: corpus.Recording):
        """
        Merges a given base recording with another recording.

        :param base: Base recording.
        :param to_add: Recording to be merged into :param:`base`.
        """
        assert base.audio == to_add.audio, "Same recording name points do different audio files"

        # Merge the speakers.
        base_spk = {spk.name: spk for spk in base.speakers}
        to_add_spk = {spk.name: spk for spk in to_add.speakers}
        for name, spk in to_add_spk.items():
            if name in base_spk:
                assert spk.__dict__ == base_spk[name].__dict__, (
                    f"Found same speaker {name} with different attributes in the base/to be added corpus.\n"
                    f"Speaker attributes (base corpus): {base_spk[name]}.\n"
                    f"Speaker attributes (corpus to be added): {spk}."
                )
            else:
                base.speakers[name] = spk

        # Merge the segments.
        base_seg = {seg.name: seg for seg in base.segments}
        add_seg = {seg.name: seg for seg in to_add.segments}
        for name, seg in add_seg.items():
            if name in base_seg:
                # Only compare segments with respect to their actual segment data.
                # Don't include the recording to which they belong, since it's bound to change.
                # Not only because it's a dynamic object, but also because it comes from a completely different corpus.
                # In practice, the equality check would yield False when comparing segments with recording objects.
                seg_without_rec = {key: value for key, value in seg.__dict__.items() if key != "recording"}
                base_seg_without_rec = {
                    key: value for key, value in base_seg[name].__dict__.items() if key != "recording"
                }
                assert seg_without_rec == base_seg_without_rec, (
                    "The same segment exists in two corpora with different parameters. "
                    "Please filter either of the two segments in the corpora to be merged. "
                    f"Affected segment name: {name}.\n"
                    f"Affected recording (base): {base_seg[name].recording.fullname()}.\n"
                    f"Affected recording (to be added): {seg.recording.fullname()}.\n"
                )
            base.add_segment(seg)


class MergeCorpusSegmentsAndAudioJob(Job):
    """
    This job merges segments and audio files based on a rasr cluster map and a list of cluster_names.
    The cluster map should map segments to something like cluster.XXX where XXX is a natural number (starting with 1).
    The lines in the cluster_names file will be used as names for the recordings in the new corpus.

    The job outputs a new corpus file + the corresponding audio files.
    """

    def __init__(self, bliss_corpus, cluster_map, cluster_names):
        self.corpus_file = bliss_corpus
        self.cluster_map = cluster_map
        self.cluster_names = cluster_names

        self.output_corpus = self.output_path("output.corpus.xml.gz", cached=True)
        self.audio_output = self.output_path("audio", True)

        self.rqmt = {"cpu": 1, "time": 1.0, "mem": 2.0}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        with uopen(self.cluster_names, "rt") as f:
            cluster_names = [l.strip() for l in f]

        clusters = collections.defaultdict(set)
        with uopen(self.cluster_map, "rt") as f:
            t = ET.parse(f)
            for mi in t.findall(".//map-item"):
                k = mi.attrib["key"]
                v = int(mi.attrib["value"].split(".")[-1]) - 1
                clusters[cluster_names[v]].add(k)

        c = corpus.Corpus()
        c.load(tk.uncached_path(self.corpus_file))

        original_segments = {}
        for s in c.segments():
            original_segments[s.fullname()] = s

        audio = {}
        transcriptions = {}
        for cluster_name in clusters:
            clusters[cluster_name] = list(sorted(clusters[cluster_name]))
            transcriptions[cluster_name] = " ".join(original_segments[s].orth for s in clusters[cluster_name])
            audio[cluster_name] = [
                (r.audio, s.start, s.end)
                for n in clusters[cluster_name]
                for s, r in [(original_segments[n], original_segments[n].recording)]
            ]

        new_c = corpus.Corpus()
        new_c.name = c.name
        for cluster_name, audio_files in audio.items():
            out_path = os.path.join(self.audio_output.get_path(), cluster_name + ".wav")
            if os.path.exists(out_path):
                os.unlink(out_path)
            with open(f"{cluster_name}.txt", "wt") as f:
                for af in audio_files:
                    f.write(f"file {af[0]}\ninpoint {af[1]}\n")
                    if not math.isinf(af[2]):
                        f.write(f"outpoint {af[2]}\n")
            self.sh(f"ffmpeg -loglevel fatal -hide_banner -f concat -safe 0 -i '{cluster_name}.txt' '{out_path}'")

            r = corpus.Recording()
            r.name = cluster_name
            r.audio = out_path
            s = corpus.Segment()
            s.name = "1"
            s.start = 0.0
            s.end = float("inf")
            s.orth = transcriptions[cluster_name]
            r.add_segment(s)

            new_c.add_recording(r)

        new_c.dump(self.output_corpus.get_path())


class ShiftCorpusSegmentStartJob(Job):
    """
    Shifts the start time of a corpus to change the fft window offset
    """

    def __init__(self, bliss_corpus, corpus_name, shift):
        """
        :param Path bliss_corpus: path to a bliss corpus file
        :param str corpus_name: name of the new corpus
        :param int shift: shift in seconds
        """
        self.bliss_corpus = bliss_corpus
        self.corpus_name = corpus_name
        self.shift = shift
        self.out_shifted_corpus = self.output_path("shifted.xml.gz")
        self.out_segments = self.output_path("shifted.segments")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        c = corpus.Corpus()
        nc = corpus.Corpus()
        segment_file_names = []

        c.load(tk.uncached_path(self.bliss_corpus))
        nc.name = self.corpus_name
        nc.speakers = c.speakers
        nc.default_speaker = c.default_speaker
        nc.speaker_name = c.speaker_name
        # store index of last segment
        for r in c.recordings:
            sr = corpus.Recording()
            sr.name = r.name
            sr.segments = r.segments
            sr.speaker_name = r.speaker_name
            sr.speakers = r.speakers
            sr.default_speaker = r.default_speaker
            sr.audio = r.audio
            nc.add_recording(sr)
            for s in sr.segments:
                segment_file_names.append(nc.name + "/" + sr.name + "/" + s.name)
                s.start += self.shift

        nc.dump(str(self.out_shifted_corpus))

        with open(str(self.out_segments), "w") as segments_outfile:
            segments_outfile.writelines(segment_file_names)


class LexiconStrategy(enum.Enum):
    PICK_FIRST = 0


class ApplyLexiconToCorpusJob(Job):
    """
    Use a bliss lexicon to convert all words in a bliss corpus into their phoneme representation.

    Currently only supports picking the first phoneme.
    """

    def __init__(
        self,
        bliss_corpus,
        bliss_lexicon,
        word_separation_orth=None,
        strategy=LexiconStrategy.PICK_FIRST,
    ):
        """
        :param Path bliss_corpus: path to a bliss corpus xml
        :param Path bliss_lexicon: path to a bliss lexicon file
        :param str|None word_separation_orth: a default word separation lemma orth. The corresponding phoneme
            (or phonemes in some special cases) are inserted between each word.
            Usually it makes sense to use something like "[SILENCE]" or "[space]" or so).
        :param LexiconStrategy strategy: strategy to determine which representation is selected
        """
        self.bliss_corpus = bliss_corpus
        self.bliss_lexicon = bliss_lexicon
        self.word_separation_orth = word_separation_orth
        self.strategy = strategy

        self.out_corpus = self.output_path("corpus.xml.gz")

    def tasks(self):
        yield Task("run", mini_task=True)

    def run(self):
        lex = lexicon.Lexicon()
        lex.load(self.bliss_lexicon.get_path())

        # build lookup dict
        lookup_dict = {}
        for lemma in lex.lemmata:
            for orth in lemma.orth:
                if orth and self.strategy == LexiconStrategy.PICK_FIRST:
                    if len(lemma.phon) > 0:
                        lookup_dict[orth] = lemma.phon[0]

        if self.word_separation_orth is not None:
            word_separation_phon = lookup_dict[self.word_separation_orth]
            print("using word separation symbol: %s" % word_separation_phon)
            separator = " %s " % word_separation_phon
        else:
            separator = " "

        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path())

        for segment in c.segments():
            try:
                words = [lookup_dict[w] for w in segment.orth.split()]
                segment.orth = separator.join(words)
            except LookupError:
                raise LookupError(
                    "Out-of-vocabulary word detected, please make sure that there are no OOVs remaining by e.g. applying G2P"
                )

        c.dump(self.out_corpus.get_path())


class MapRecordingsJob(Job):
    """
    Applies a function to all recordings of a given corpus.
    """

    __sis_hash_exclude__ = {"corpus_load_reformat_orth": True}

    def __init__(
        self,
        bliss_corpus: tk.Path,
        recording_callable: Callable[[corpus.Recording], corpus.Recording],
        *,
        corpus_load_reformat_orth: bool = True,
    ):
        """
        :param bliss_corpus: Corpus for which to sort the segments.
        :param recording_callable: Callable to modify a given recording. Returns the modified recording.
        :param reformat_orth: If `True`, the corpus loading will remove newline characters
            and multiple spaces inside the text.

            Defaults to `True` (initial behavior of :class:`Corpus`).
        """
        self.bliss_corpus = bliss_corpus
        self.recording_callable = recording_callable
        self.corpus_load_reformat_orth = corpus_load_reformat_orth

        self.out_bliss_corpus = self.output_path("out.xml.gz")

        self.rqmt = {"cpu": 1, "mem": 2.0, "time": 1.0}

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt)

    def map_recordings(self, corpus: corpus.Corpus, recording_callable: Callable[[corpus.Recording], corpus.Recording]):
        """
        Applies the mapping provided in :param:`recording_callable` to all recordings in :param:`corpus`.
        :return: Nothing. The corpus is modified in-place.
        """
        corpus.recordings = list(map(recording_callable, corpus.recordings))

    def run(self):
        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path(), reformat_orth=self.corpus_load_reformat_orth)

        self.map_recordings(c, self.recording_callable)
        for sc in c.subcorpora:
            self.map_recordings(sc, self.recording_callable)

        c.dump(self.out_bliss_corpus.get_path())


class IntegrateContextIntoOrthJob(Job):
    """
    Integrates `left-context-orth`/`right-context-orth` of each segment into its corresponding `orth`.
    """

    def __init__(self, bliss_corpus: tk.Path):
        self.bliss_corpus = bliss_corpus

        self.out_bliss_corpus = self.output_path("out.xml.gz")

        self.rqmt = {"mem": 1.0, "time": 1.0}

    def tasks(self):
        yield Task("run", resume="run", rqmt=self.rqmt)

    def run(self):
        c = corpus.Corpus()
        c.load(self.bliss_corpus.get_path())

        for segment in c.segments():
            segment.orth = segment.full_orth()
            segment.left_context_orth = None
            segment.right_context_orth = None

        c.dump(self.out_bliss_corpus.get_path())


def _init_probe_worker(*, log_decoder: bool):
    """
    Imports the decoder and limits it to one thread.

    :param log_decoder: warn if torchcodec cannot be used
    """
    from i6_core.lib.audio import _torchcodec_audio_decoder

    if _torchcodec_audio_decoder() is not None:
        import torch

        torch.set_num_threads(1)
        return
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"torchcodec cannot be imported and {' and '.join(missing)} not found, one is needed")
    if log_decoder:
        logging.warning("torchcodec cannot be imported, using the much slower ffmpeg command line for every file")


def _probe_tracks(audio_file: str, *, window_kwargs: dict, channel_kwargs: dict) -> tuple[float, int, list[int]] | str:
    """
    :return: duration, number of channels and the tracks of the file (none if the duration is 0),
        or the error if the file cannot be decoded
    :raises OSError: if the file cannot be read, or a decoder process was killed from outside
    """
    from i6_core.lib.audio import audio_info, decode_audio_windows, distinct_channels

    # a missing or unreadable file is not a corrupt one, the decoders report both alike
    with open(audio_file, "rb") as f:
        f.read(1)
    try:
        duration, num_channels = audio_info(audio_file)
        if duration <= 0.0:
            return duration, num_channels, []
        # also for mono files, to find those with a good header but broken audio
        wav, duration = decode_audio_windows(audio_file, duration=duration, **window_kwargs)  # (T, C)
        return duration, num_channels, distinct_channels(wav, **channel_kwargs)
    except (OSError, MemoryError):
        raise
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def _probe_worker(receivers: list, sender, audio_files: list[str], log_decoder: bool, kwargs: dict):
    """
    Sends "ready" once the decoder is imported, then the result of `_probe_tracks` per file.

    :param receivers: receiving ends of the pipes of all workers, inherited from the parent
    """
    for receiver in receivers:
        receiver.close()  # else sending would block forever, instead of fail, if the parent dies
    _init_probe_worker(log_decoder=log_decoder)
    sender.send("ready")
    for audio_file in audio_files:
        sender.send(_probe_tracks(audio_file, **kwargs))
    sender.close()


def _probe_files(audio_files: list[str], *, num_workers: int, **kwargs) -> list[tuple[float, int, list[int]] | str]:
    """
    Runs `_probe_tracks` in `num_workers` processes, each with its own share of the files. Some corrupt files crash
    the in-process decoder. The first file of the share without a result is then the culprit, and a new process
    continues after it. This is why there is no `ProcessPoolExecutor`, which fails as a whole if a process dies.

    :return: result of `_probe_tracks` per file, in the order of `audio_files`
    """
    from i6_core.lib.audio import CRASH_SIGNALS

    # fork, since workers started fresh (forkserver, the default since python 3.14) run in the job's work dir,
    # where sisyphus cannot find the recipes to import i6_core from
    ctx = multiprocessing.get_context("fork")
    results = [None] * len(audio_files)
    workers = {}  # receiver -> process, indices of the files without a result
    started = set()  # receivers of the workers that have sent "ready"

    def start_worker(indices: collections.deque, *, log_decoder: bool):
        receiver, sender = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_probe_worker,
            args=([*workers, receiver], sender, [audio_files[i] for i in indices], log_decoder, kwargs),
            daemon=True,
        )
        process.start()
        sender.close()  # else it, and its copies in later workers, would prevent the EOFError when the worker dies
        workers[receiver] = (process, indices)

    try:
        for w in range(min(num_workers, len(audio_files))):
            start_worker(collections.deque(range(w, len(audio_files), num_workers)), log_decoder=w == 0)
        while workers:
            for receiver in multiprocessing.connection.wait(list(workers)):
                process, indices = workers[receiver]
                try:
                    message = receiver.recv()
                except EOFError:
                    pass
                else:
                    if receiver in started:
                        results[indices.popleft()] = message
                    else:
                        started.add(receiver)  # the first message only says that the worker has started
                    continue

                process.join()
                del workers[receiver]
                receiver.close()
                if receiver not in started:
                    raise RuntimeError(
                        f"a probe worker failed to start, exit code {process.exitcode}, see its error above"
                    )
                if not indices:
                    continue  # also if the worker crashed on exit, after the last file
                audio_file = audio_files[indices[0]]
                if -process.exitcode not in CRASH_SIGNALS:
                    raise RuntimeError(
                        f"probing failed at {audio_file}, exit code {process.exitcode}, see its error above"
                    )
                error = f"decoder crashed with {signal.Signals(-process.exitcode).name}"
                logging.warning(f"{error}: {audio_file}")
                results[indices.popleft()] = error
                if indices:
                    start_worker(indices, log_decoder=False)
    finally:
        for process, _ in workers.values():  # only left if one of them failed
            process.terminate()
    return results


class AddSegmentPerChannelJob(Job):
    """
    Adds segments `1`, `2`, ... to each recording of a corpus without segments, e.g. of
    `i6_core.corpus.create.AudioFilesToCorpusJob`: one covering the whole file per channel that carries a
    distinct signal, with the channel as its `track` (see `distinct_channels`). Of channels that are copies,
    the loudest is kept, and channels that are silent next to the loudest are dropped, so mono audio and stereo
    audio with copied channels get one segment.

    Recordings whose audio file is empty or corrupt, i.e. cannot be opened or decoded, are excluded, also if the
    file crashes the decoder. Files that are missing or cannot be read fail the job.

    The duration is read from the file header (see `audio_info`). Only `channel_check_windows` windows of together
    `channel_check_seconds`, spread from the start to the end of the file, are decoded, so long files need little
    memory, but damage between the windows is not noticed. If the window at the end shows that the duration is wrong,
    e.g. since the header only has an estimate, the whole file is decoded to measure it.

    The files are probed by one worker process per cpu in `rqmt`.

    The audio is decoded with torchcodec if it is installed, else with the much slower ffmpeg command line.

    `summary.json` holds the number of recordings, hours and tracks, and the excluded files: `unreadable` with
    their error and `empty`. The job fails, after writing it, if no recording is left.
    """

    sample_rate = 16000

    def __init__(
        self,
        *,
        corpus: tk.Path,
        channel_check_seconds: float = 60.0,
        channel_check_windows: int = 3,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
    ):
        """
        :param corpus: Bliss corpus without segments
        :param channel_check_seconds: audio seconds used to decide which channels are distinct
        :param channel_check_windows: number of windows the `channel_check_seconds` are split into
        :param channel_max_correlation: channels with a higher absolute correlation are copies
        :param channel_min_rms_ratio: channels quieter than this times the loudest channel are dropped
        """
        self.corpus = corpus
        self.channel_check_seconds = channel_check_seconds
        self.channel_check_windows = channel_check_windows
        self.channel_max_correlation = channel_max_correlation
        self.channel_min_rms_ratio = channel_min_rms_ratio

        self.out_corpus = self.output_path("corpus.xml.gz")
        self.out_summary = self.output_path("summary.json")

        self.rqmt = {"cpu": 8, "mem": 8, "time": 8}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        c = corpus.Corpus()
        c.load(self.corpus.get_path())
        recordings = list(c.all_recordings())
        for recording in recordings:
            assert not recording.segments, f"recording {recording.fullname()} already has segments"

        probes = _probe_files(
            [recording.audio for recording in recordings],
            num_workers=self.rqmt["cpu"],
            window_kwargs={
                "sample_rate": self.sample_rate,
                "num_windows": self.channel_check_windows,
                "window_seconds": self.channel_check_seconds / self.channel_check_windows,
            },
            channel_kwargs={
                "max_correlation": self.channel_max_correlation,
                "min_rms_ratio": self.channel_min_rms_ratio,
            },
        )

        summary = {"recordings": 0, "hours": 0.0, "tracks": {}, "unreadable": [], "empty": []}
        excluded = []
        for recording, probe in zip(recordings, probes):
            entry = {"name": recording.name, "audio": recording.audio}
            if isinstance(probe, str):
                summary["unreadable"].append({**entry, "error": probe})
                excluded.append(recording)
                continue
            duration, num_channels, tracks = probe
            if not tracks:
                summary["empty"].append(entry)
                excluded.append(recording)
                continue
            for i, track in enumerate(tracks, start=1):
                segment = corpus.Segment(start=0.0, end=duration, track=track)
                segment.name = str(i)
                recording.add_segment(segment)
            summary["recordings"] += 1
            summary["hours"] += duration / 3600
            key = f"{num_channels}ch_{len(tracks)}tracks"
            summary["tracks"][key] = summary["tracks"].get(key, 0) + 1
        c.remove_recordings(excluded)
        logging.info(
            f"excluded {len(excluded)} of {len(recordings)} recordings: "
            f"{len(summary['unreadable'])} unreadable, {len(summary['empty'])} empty"
        )

        with open(self.out_summary.get_path(), "wt") as f:
            json.dump(summary, f, indent=2)
        assert summary["recordings"] > 0, f"no audio file could be decoded, see {self.out_summary.get_path()}"
        c.dump(self.out_corpus.get_path())
