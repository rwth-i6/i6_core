"""
Speaker diarization of whole recordings with NeMo Sortformer models.
"""

__all__ = ["SortformerDiarizeRecordingsJob"]

import math
import sys
import time

from sisyphus import tk

from .base import DiarizeRecordingsJob, _load_streams, _synchronize

# 30.4 s input buffer, the offline configuration of nvidia/Nemotron-3-Diarization
OFFLINE_STREAMING_PARAMS = {
    "spkcache_len": 264,
    "fifo_len": 40,
    "chunk_len": 340,
    "chunk_right_context": 40,
    "spkcache_update_period": 300,
}


class _Slot:
    """
    A stream in a slot of the streaming model.
    """

    def __init__(self, *, key, features, num_frames: int):
        self.key = key
        self.features = features  # (F, T)
        self.num_frames = num_frames
        self.pos = 0
        self.preds = []
        self.seconds = 0.0


class SortformerDiarizeRecordingsJob(DiarizeRecordingsJob):
    """
    NeMo Sortformer diarization of whole audio files, see `DiarizeRecordingsJob`. The model is loaded with
    `SortformerEncLabelModel.from_pretrained` and run with the streaming parameters `streaming_params` of
    its `sortformer_modules`. The recordings of a task are cut in shard order into windows of at most half
    of `max_batch_cache_seconds` (duration times channels, probed by `num_probe_threads` threads ahead of
    the windows). While the model diarizes a window, `num_workers` threads decode the next window. The
    streams (one per track) run through `batch_size` slots of the streaming model, one chunk per step: a slot
    whose stream ends takes the next stream, so no slot waits for the longest stream of a batch.
    Postprocessing runs in a background thread.
    """

    def __init__(
        self,
        *,
        audio_files: list[tk.Path],
        corpus_name: str,
        python_site_pkg: tk.Path,
        num_shards: int,
        diarization_model: str = "nvidia/Nemotron-3-Diarization",
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
        streaming_params: dict[str, int] | None = None,
        postprocessing_yaml: tk.Path | None = None,
        batch_size: int = 8,
        bf16: bool = True,
        compile_encoder: bool = True,
        max_batch_cache_seconds: float = 9 * 3600.0,
        num_probe_threads: int = 16,
        num_workers: int | None = None,
    ):
        """
        :param audio_files: text files with one audio file path per line
        :param corpus_name: name of the corpora
        :param python_site_pkg: site-packages with NeMo
        :param num_shards: number of tasks and corpus files, at most the number of recordings
        :param diarization_model: Sortformer model on the HuggingFace hub
        :param channel_check_seconds: audio seconds used to decide whether the channels differ
        :param channel_max_correlation: channels with a higher correlation are copies
        :param channel_min_rms_ratio: channels with a lower rms ratio are copies
        :param streaming_params: attributes of the model's `sortformer_modules` (`spkcache_len`, `fifo_len`,
            `chunk_len`, `chunk_right_context`, `spkcache_update_period`, all in 80 ms frames); None for
            `OFFLINE_STREAMING_PARAMS`
        :param postprocessing_yaml: NeMo postprocessing parameters (onset, offset, padding, ...); None for
            NeMo's defaults
        :param batch_size: streams diarized at once, one chunk each per step
        :param bf16: cast the model to bf16 (needs Ampere or newer), TF32 matmuls otherwise
        :param compile_encoder: `torch.compile` the encoders with dynamic shapes
        :param max_batch_cache_seconds: decoded audio held in memory at once, in seconds times channels; the
            current and the next window hold half of it each
        :param num_probe_threads: threads reading the durations and channels of the audio files
        :param num_workers: audio decoding threads per task; None for the `cpu` of the rqmt
        """
        super().__init__(
            audio_files=audio_files,
            corpus_name=corpus_name,
            python_site_pkg=python_site_pkg,
            diarization_model=diarization_model,
            num_shards=num_shards,
            channel_check_seconds=channel_check_seconds,
            channel_max_correlation=channel_max_correlation,
            channel_min_rms_ratio=channel_min_rms_ratio,
            num_workers=num_workers,
        )
        self.streaming_params = streaming_params
        self.postprocessing_yaml = postprocessing_yaml
        self.batch_size = batch_size
        self.bf16 = bf16
        self.compile_encoder = compile_encoder
        self.max_batch_cache_seconds = max_batch_cache_seconds
        self.num_probe_threads = num_probe_threads

    def _load_pipeline(self):
        sys.path.insert(0, self.python_site_pkg.get_path())
        import torch
        from nemo.collections.asr.models import SortformerEncLabelModel

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = SortformerEncLabelModel.from_pretrained(
            self.diarization_model, map_location=torch.device("cuda")
        ).eval()
        for key, value in (self.streaming_params or OFFLINE_STREAMING_PARAMS).items():
            assert hasattr(model.sortformer_modules, key), f"sortformer_modules has no {key}"
            setattr(model.sortformer_modules, key, value)
        model._check_streaming_parameters()
        # streams of a batch advance independently, not in lockstep
        model.async_streaming = True
        if self.bf16:
            model = model.to(dtype=torch.bfloat16)
        if self.compile_encoder:
            eager_forward = model.encoder.forward
            compiled_forward = torch.compile(eager_forward, dynamic=True)

            def encoder_forward(audio_signal, length, bypass_pre_encode=False):
                # Inductor fails on one flex attention block, pytorch/pytorch#202850
                if bypass_pre_encode and audio_signal.shape[1] == 128:
                    return eager_forward(audio_signal, length, bypass_pre_encode=bypass_pre_encode)
                return compiled_forward(audio_signal, length, bypass_pre_encode=bypass_pre_encode)

            model.encoder.forward = encoder_forward
            if model.transformer_encoder is not None and len(model.transformer_encoder.layers) > 0:
                model.transformer_encoder = torch.compile(model.transformer_encoder, dynamic=True)
        return model

    def _sample_rate(self, pipeline) -> int:
        return pipeline.preprocessor._sample_rate

    def _diarize(self, pipeline, stream) -> list[tuple[str, float, float]]:
        (_, preds, _), *_ = self._stream_preds(pipeline, [(None, stream[0])])
        return self._segments(pipeline, preds)

    def _windows(self, shard: list[tuple[str, str]], probes):
        """
        :param probes: `(duration, channels)` per recording of the shard, in shard order
        :return: the recordings in shard order, cut into windows of at most half of `max_batch_cache_seconds`
            in seconds times channels
        """
        window, seconds = [], 0.0
        for recording, (duration, num_channels) in zip(shard, probes):
            if window and seconds + duration * num_channels > self.max_batch_cache_seconds / 2:
                yield window
                window, seconds = [], 0.0
            window.append(recording)
            seconds += duration * num_channels
        if window:
            yield window

    def _diarize_shard(self, shard: list[tuple[str, str]]):
        import functools
        from concurrent.futures import ThreadPoolExecutor

        from i6_core.lib.audio import probe_audio

        probe_pool = ThreadPoolExecutor(self.num_probe_threads)
        decode_pool = ThreadPoolExecutor(self.num_workers or self.rqmt["cpu"])
        postprocess_pool = ThreadPoolExecutor(1)
        try:
            windows = self._windows(shard, probe_pool.map(probe_audio, [audio_file for _, audio_file in shard]))
            pipeline = self._load_pipeline()
            sample_rate = self._sample_rate(pipeline)
            load = functools.partial(_load_streams, sample_rate=sample_rate, **self._channel_kwargs())
            pending = {}
            num_done = 0

            def streams():
                nonlocal num_done
                window = next(windows, None)
                loading = [decode_pool.submit(load, audio_file) for _, audio_file in window] if window else []
                while window is not None:
                    loaded = [future.result() for future in loading]
                    next_window = next(windows, None)
                    loading = [decode_pool.submit(load, audio_file) for _, audio_file in next_window or []]
                    for (name, audio_file), (num_channels, tracks, recording_streams) in zip(window, loaded):
                        duration = recording_streams.shape[-1] / sample_rate
                        kwargs = {"duration": duration, "num_channels": num_channels, "tracks": tracks}
                        if duration < 1.0:
                            self._add_db_recording(
                                name, self._result(name, audio_file, **kwargs, segments=None, seconds=0.0)
                            )
                            num_done += 1
                            continue
                        pending[name] = {
                            "audio_file": audio_file,
                            "kwargs": kwargs,
                            "segments": [None] * len(tracks),
                            "remaining": len(tracks),
                            "seconds": 0.0,
                        }
                        for k, stream in enumerate(recording_streams):
                            yield (name, k), stream
                    loaded = None
                    window = next_window

            def finish(key, segments_future, seconds: float):
                nonlocal num_done
                name, k = key
                entry = pending[name]
                entry["segments"][k] = segments_future.result()
                entry["seconds"] += seconds
                entry["remaining"] -= 1
                if entry["remaining"] == 0:
                    del pending[name]
                    result = self._result(
                        name,
                        entry["audio_file"],
                        **entry["kwargs"],
                        segments=entry["segments"],
                        seconds=entry["seconds"],
                    )
                    self._add_db_recording(name, result)
                    num_done += 1
                    if num_done % 1000 == 0:
                        print(f"[{num_done}/{len(shard)}]", flush=True)

            postprocessing = []
            for key, preds, seconds in self._stream_preds(pipeline, streams()):
                postprocessing.append((key, postprocess_pool.submit(self._segments, pipeline, preds), seconds))
                while postprocessing and postprocessing[0][1].done():
                    finish(*postprocessing.pop(0))
            for item in postprocessing:
                finish(*item)
            assert not pending, f"{len(pending)} recordings not finished"
            print(f"[{num_done}/{len(shard)}]", flush=True)
        finally:
            probe_pool.shutdown(cancel_futures=True)
            decode_pool.shutdown(cancel_futures=True)
            postprocess_pool.shutdown(cancel_futures=True)

    def _stream_preds(self, pipeline, streams):
        """
        :param streams: `(key, (T,) audio)` per stream
        :return: yields `(key, (T', num_speakers) speaker probabilities on the CPU, seconds)` per stream,
            in the order the streams end; seconds is the stream's share of the step times
        """
        import torch

        modules = pipeline.sortformer_modules
        assert modules.chunk_left_context == 0, "slots need chunks without left context"
        assert pipeline.async_streaming, "slots need per-row streaming states"
        chunk = modules.chunk_len * modules.subsampling_factor
        window = chunk + modules.chunk_right_context * modules.subsampling_factor
        output_factor = pipeline.output_subsampling_factor
        device = pipeline.device
        slots = [None] * self.batch_size
        state = modules.init_streaming_state(batch_size=len(slots), async_streaming=True, device=device)
        streams = iter(streams)
        exhausted = False
        while True:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                fresh = []
                for i in range(len(slots)):
                    if slots[i] is not None or exhausted:
                        continue
                    item = next(streams, None)
                    if item is None:
                        exhausted = True
                        break
                    key, audio = item
                    features, lengths = pipeline.process_signal(
                        audio_signal=audio[None].to(device, non_blocking=True),
                        audio_signal_length=torch.tensor([audio.shape[0]], device=device),
                    )  # (1, T) -> (1, F, T')
                    num_frames = int(lengths[0])
                    slots[i] = _Slot(key=key, features=features[0, :, :num_frames], num_frames=num_frames)
                    fresh.append(i)
                if fresh:
                    _reset_rows(state, torch.tensor(fresh, device=device))
                active = [i for i, slot in enumerate(slots) if slot is not None]
                if not active:
                    return
                if len(active) < len(slots):
                    state = _select_rows(state, torch.tensor(active, device=device))
                    slots = [slots[i] for i in active]

                _synchronize()
                start_time = time.monotonic()
                num_features = slots[0].features.shape[0]
                signal = torch.zeros((len(slots), window, num_features), device=device)
                lengths = []
                for i, slot in enumerate(slots):
                    piece = slot.features[:, slot.pos : slot.pos + window]  # (F, W)
                    signal[i, : piece.shape[1]] = piece.T
                    lengths.append(piece.shape[1])
                state, preds = pipeline.forward_streaming_step(
                    processed_signal=signal,
                    processed_signal_length=torch.tensor(lengths, device=device),
                    streaming_state=state,
                    total_preds=torch.zeros((len(slots), 0, modules.n_spk), device=device),
                    left_offset=0,
                    right_offset=window - chunk,
                )  # (B, W, F) -> (B, chunk / output_factor, num_speakers)
                _synchronize()
                seconds = (time.monotonic() - start_time) / len(slots)

                done = []
                for i, slot in enumerate(slots):
                    slot.preds.append(preds[i])
                    slot.seconds += seconds
                    slot.pos += chunk
                    if slot.pos >= slot.num_frames:
                        num_outputs = math.ceil(slot.num_frames / output_factor)
                        done.append((slot.key, torch.cat(slot.preds)[:num_outputs].float().cpu(), slot.seconds))
                        slots[i] = None
            yield from done

    def _segments(self, pipeline, preds) -> list[tuple[str, float, float]]:
        """
        :param preds: (T', num_speakers) speaker probabilities of one stream
        :return: the diarized `(speaker, start, end)`, like NeMo's `diarize`
        """
        from nemo.collections.asr.parts.utils.speaker_utils import generate_diarization_output_lines
        from nemo.collections.asr.parts.utils.vad_utils import (
            binarization_vectorized,
            filtering,
            load_postprocessing_from_yaml,
        )

        if not hasattr(self, "_postprocessing_params"):
            params = load_postprocessing_from_yaml(
                self.postprocessing_yaml.get_path() if self.postprocessing_yaml else None
            )
            self._postprocessing_params = {
                "onset": float(params.get("onset", 0.5)),
                "offset": float(params.get("offset", 0.5)),
                "pad_onset": float(params.get("pad_onset", 0.0)),
                "pad_offset": float(params.get("pad_offset", 0.0)),
                "frame_length_in_sec": 0.01 * pipeline.output_subsampling_factor,
                "min_duration_on": float(params.get("min_duration_on", 0.0)),
                "min_duration_off": float(params.get("min_duration_off", 0.0)),
                "filter_speech_first": float(params.get("filter_speech_first", 1.0)),
            }
        params = self._postprocessing_params
        timestamps = []
        for speaker in range(preds.shape[-1]):
            speech = binarization_vectorized(preds[:, speaker], params)
            if speech.numel() > 0:
                speech = filtering(speech, params)
            timestamps.append([[round(start, 2), round(end, 2)] for start, end in speech.tolist()])
        segments = []
        for line in generate_diarization_output_lines(speaker_timestamps=timestamps, model_spk_num=len(timestamps)):
            start, end, speaker = line.split()
            segments.append((speaker, float(start), float(end)))
        return segments


def _reset_rows(state, rows):
    """
    Resets the streaming state of `rows` to the initial state.
    """
    import torch

    for value in vars(state).values():
        if torch.is_tensor(value) and value.dim() > 0:
            value[rows] = 0


def _select_rows(state, rows):
    """
    :return: the streaming state of `rows` only
    """
    import torch

    for name, value in list(vars(state).items()):
        if torch.is_tensor(value) and value.dim() > 0:
            setattr(state, name, value[rows])
    return state
