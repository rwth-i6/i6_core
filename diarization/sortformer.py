"""
Speaker diarization of whole recordings with NeMo Sortformer models.
"""

__all__ = ["SortformerDiarizeRecordingsJob"]

import glob
import math
import os
import sys
import time

from sisyphus import tk

from .base import DiarizeRecordingsJob, _synchronize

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
    `SortformerEncLabelModel.from_pretrained`, or `restore_from` for a local `.nemo` file, and run with the streaming
    parameters `streaming_params` of its `sortformer_modules`. The streams run through `batch_size` slots of the
    streaming model, one chunk per step: a slot whose stream ends takes the next stream, also across windows, so no
    slot waits for the longest stream of a batch. Postprocessing runs in a background thread.
    """

    def __init__(
        self,
        *,
        files: tk.Path | list[tk.Path] | None,
        corpus_name: str,
        python_site_pkg: tk.Path,
        num_shards: int,
        diarization_model: str | tk.Path = "nvidia/Nemotron-3-Diarization",
        bliss_corpus: tk.Path | None = None,
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
        max_batch_cache_seconds: float = 9 * 3600.0,
        num_probe_threads: int = 16,
        num_decode_threads: int | None = None,
        streaming_params: dict[str, int] | None = None,
        postprocessing_yaml: tk.Path | None = None,
        batch_size: int = 8,
        bf16: bool = True,
        compile_encoder: bool = True,
    ):
        """
        See `DiarizeRecordingsJob` for the other parameters.

        :param python_site_pkg: site-packages with NeMo
        :param diarization_model: Sortformer model on the HuggingFace hub, or a local `.nemo` file or a directory
            holding one
        :param streaming_params: attributes of the model's `sortformer_modules` (`spkcache_len`, `fifo_len`,
            `chunk_len`, `chunk_right_context`, `spkcache_update_period`, all in 80 ms frames); None for
            `OFFLINE_STREAMING_PARAMS`
        :param postprocessing_yaml: NeMo postprocessing parameters (onset, offset, padding, ...); None for
            NeMo's defaults
        :param batch_size: streams diarized at once, one chunk each per step
        :param bf16: cast the model to bf16 (needs Ampere or newer), TF32 matmuls otherwise
        :param compile_encoder: `torch.compile` the encoders with dynamic shapes
        """
        super().__init__(
            files=files,
            corpus_name=corpus_name,
            python_site_pkg=python_site_pkg,
            diarization_model=diarization_model,
            num_shards=num_shards,
            bliss_corpus=bliss_corpus,
            channel_check_seconds=channel_check_seconds,
            channel_max_correlation=channel_max_correlation,
            channel_min_rms_ratio=channel_min_rms_ratio,
            max_batch_cache_seconds=max_batch_cache_seconds,
            num_probe_threads=num_probe_threads,
            num_decode_threads=num_decode_threads,
        )
        self.streaming_params = streaming_params
        self.postprocessing_yaml = postprocessing_yaml
        self.batch_size = batch_size
        self.bf16 = bf16
        self.compile_encoder = compile_encoder

    def _load_model(self):
        sys.path.insert(0, self.python_site_pkg.get_path())
        import torch
        from nemo.collections.asr.models import SortformerEncLabelModel

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
        if isinstance(self.diarization_model, tk.Path):
            path = self.diarization_model.get_path()
            if os.path.isdir(path):
                (path,) = glob.glob(os.path.join(path, "*.nemo"))
            model = SortformerEncLabelModel.restore_from(path, map_location=device)
        else:
            model = SortformerEncLabelModel.from_pretrained(self.diarization_model, map_location=device)
        model = model.eval()
        assert model.preprocessor._sample_rate == self.sample_rate, model.preprocessor._sample_rate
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

    def _diarize_streams(self, streams):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        pipeline = self._load_model()
        postprocess_pool = ThreadPoolExecutor(1)
        try:
            postprocessing = deque()
            for key, preds, seconds in self._stream_preds(pipeline, streams):
                postprocessing.append((key, postprocess_pool.submit(self._segments, pipeline, preds), seconds))
                while postprocessing and postprocessing[0][1].done():
                    key, future, seconds = postprocessing.popleft()
                    yield key, future.result(), seconds
            for key, future, seconds in postprocessing:
                yield key, future.result(), seconds
        finally:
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
