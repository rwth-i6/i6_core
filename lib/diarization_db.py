"""
Speaker diarization results in the ASR results DB format of :mod:`i6_core.lib.asr_results_db`.

Per recording, each speaker turn is one hypothesis segment without tokens, named `<recording>/1`, `<recording>/2`, ...
in the order of the turns, with its start and end, the speaker `SpeakerInfo(id="<recording>_<speaker>",
name="<speaker>")` (speaker ids are unique within the file) and the 1-based audio channel as segment property
`channel`.
"""

__all__ = ["turn_segments", "read_turns"]

from collections.abc import Sequence

import numpy as np

from i6_core.lib.asr_results import SpeakerInfo
from i6_core.lib.asr_results_db import ASRResultsDBReader, HypothesisSegmentArrays
from i6_core.lib.rttm import RttmSpeakerTurn


def turn_segments(recording: str, turns: Sequence[tuple[str, int, float, float]]) -> list[HypothesisSegmentArrays]:
    """
    :param recording: name of the recording
    :param turns: `(speaker, channel, start, end)` per turn, in recording order
    :return: the segments of the turns
    """
    no_times = np.zeros(0, dtype=np.int64)
    return [
        HypothesisSegmentArrays(
            name=f"{recording}/{i}",
            tokens=[],
            starts_ms=no_times,
            ends_ms=no_times,
            start=start,
            end=end,
            speaker=SpeakerInfo(id=f"{recording}_{speaker}", name=speaker),
            properties={"channel": channel},
        )
        for i, (speaker, channel, start, end) in enumerate(turns, start=1)
    ]


def read_turns(reader: ASRResultsDBReader, recording: str) -> list[RttmSpeakerTurn]:
    """
    :param recording: name of the recording
    :return: the turns of the recording, sorted by start and end
    :raises KeyError: if the file has no recording of that name
    """
    turns = [
        RttmSpeakerTurn(
            file=recording,
            channel=(segment.properties or {}).get("channel", 1),
            start=segment.start,
            duration=segment.end - segment.start,
            speaker=segment.speaker.name,
        )
        for segment in reader.get_recording_arrays(recording).segments
    ]
    return sorted(turns, key=lambda t: (t.start, t.end))
