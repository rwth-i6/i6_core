"""
Speaker diarization of whole recordings with pyannote pipelines.
"""

__all__ = ["PyannoteDiarizeRecordingsJob"]

import os
import time

from sisyphus import tk

from .base import DiarizeRecordingsJob, _synchronize

_worker = {}


def _init_worker(job: "PyannoteDiarizeRecordingsJob"):
    _worker["job"] = job
    _worker["pipeline"] = job._load_model()


def _diarize_in_worker(key, stream) -> tuple:
    """
    :param stream: (T,) numpy audio
    :return: `(key, diarized (speaker, start, end), seconds)`
    """
    import torch

    _synchronize()
    start_time = time.monotonic()
    segments = _worker["job"]._diarize(_worker["pipeline"], torch.from_numpy(stream)[None])  # (T,) -> (1, T)
    _synchronize()
    return key, segments, time.monotonic() - start_time


def _embed(model, waveforms, weights, *, bf16: bool):
    """
    :param model: pyannote WeSpeaker ResNet
    :param waveforms: (B, 1, T)
    :param weights: (B, S, T') pooling weights per speaker
    :return: (B, S, F) speaker embeddings
    """
    import torch

    fbank = model.compute_fbank(waveforms)  # (B, 1, T) -> (B, T', F)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        frames = model.resnet.forward_frames(fbank)
    embeddings = model.resnet.forward_embedding(frames.float(), weights=weights)
    return embeddings[1] if isinstance(embeddings, tuple) else embeddings


def _get_embeddings(pipeline, file, binary_segmentations, exclude_overlap: bool = False, hook=None, *, embed):
    """
    pyannote's `SpeakerDiarization.get_embeddings` with one embedding forward per chunk instead of per (chunk, speaker),
    the speakers differing only in their pooling weights.

    :param embed: `_embed` with bound model
    :return: (B, S, F) embeddings per chunk and local speaker
    """
    import math

    import numpy as np
    import torch
    import torch.nn.functional as F

    num_chunks, num_frames, _ = binary_segmentations.data.shape
    masks = np.nan_to_num(binary_segmentations.data, nan=0.0).astype(np.float32)  # (B, T', S)
    if exclude_overlap:
        num_samples = binary_segmentations.sliding_window.duration * pipeline._embedding.sample_rate
        min_num_frames = math.ceil(num_frames * pipeline._embedding.min_num_samples / num_samples)
        clean = masks * (masks.sum(axis=2, keepdims=True) < 2)
        masks = np.where(clean.sum(axis=1, keepdims=True) > min_num_frames, clean, masks)
    masks = torch.from_numpy(masks).transpose(1, 2)  # (B, T', S) -> (B, S, T')

    chunks = [chunk for chunk, _ in binary_segmentations]
    batch_size = pipeline.embedding_batch_size
    embeddings = []
    with torch.inference_mode():
        for i in range(0, num_chunks, batch_size):
            waveforms = torch.stack([pipeline._audio.crop(file, c, mode="pad")[0] for c in chunks[i : i + batch_size]])
            weights = masks[i : i + batch_size]
            size = waveforms.shape[0]
            # fixed batch shape avoids recompilation
            waveforms = F.pad(waveforms, (0, 0, 0, 0, 0, batch_size - size))  # (b, 1, T) -> (B, 1, T)
            weights = F.pad(weights, (0, 0, 0, 0, 0, batch_size - size))  # (b, S, T') -> (B, S, T')
            batch = embed(waveforms.to(pipeline.device), weights.to(pipeline.device))
            embeddings.append(batch[:size].float().cpu())
    return torch.cat(embeddings).numpy()


class PyannoteDiarizeRecordingsJob(DiarizeRecordingsJob):
    """
    pyannote diarization of whole audio files, see `DiarizeRecordingsJob`. The pipeline is loaded from a local
    copy or from the HuggingFace hub with the token of `huggingface_hub.get_token`. `num_workers` processes per task,
    each with its own pipeline on the GPU, diarize one stream at a time, overlapping the CPU parts of the pipeline with
    the GPU. With `deduplicate_embeddings`, which assumes a WeSpeaker ResNet speaker embedding (as in
    `pyannote/speaker-diarization-3.1` and `-community-1`), the embedding model runs once per chunk for
    all its local speakers instead of once per (chunk, speaker).
    """

    def __init__(
        self,
        *,
        files: tk.Path | list[tk.Path] | None,
        corpus_name: str,
        python_site_pkg: tk.Path,
        num_shards: int,
        diarization_model: str | tk.Path = "pyannote/speaker-diarization-community-1",
        bliss_corpus: tk.Path | None = None,
        channel_check_seconds: float = 60.0,
        channel_max_correlation: float = 0.99,
        channel_min_rms_ratio: float = 0.01,
        max_batch_cache_seconds: float = 9 * 3600.0,
        num_probe_threads: int = 16,
        num_decode_threads: int | None = None,
        deduplicate_embeddings: bool = True,
        embedding_bf16: bool = True,
        compile_embedding: bool = True,
        num_workers: int | None = None,
    ):
        """
        See `DiarizeRecordingsJob` for the other parameters.

        :param python_site_pkg: site-packages with pyannote.audio
        :param diarization_model: pyannote pipeline on the HuggingFace hub, or a local copy of it
        :param deduplicate_embeddings: one embedding forward per chunk for all its local speakers; needs a
            WeSpeaker ResNet embedding, False for other embeddings (pyannote's own `get_embeddings`)
        :param embedding_bf16: run the embedding ResNet in bf16 autocast (needs Ampere or newer and
            `deduplicate_embeddings`)
        :param compile_embedding: `torch.compile` the embedding model (needs `deduplicate_embeddings`)
        :param num_workers: processes per task, each with its own pipeline on the GPU and `cpu // num_workers`
            CPU threads; None for one less than the `cpu` of the rqmt, at most 4
        """
        assert deduplicate_embeddings or not (embedding_bf16 or compile_embedding), (
            "embedding_bf16 and compile_embedding need deduplicate_embeddings"
        )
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
        self.deduplicate_embeddings = deduplicate_embeddings
        self.embedding_bf16 = embedding_bf16
        self.compile_embedding = compile_embedding
        self.num_workers = num_workers

    def _num_workers(self) -> int:
        return self.num_workers or max(1, min(self.rqmt["cpu"] - 1, 4))

    def _diarize_streams(self, streams):
        import multiprocessing
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait

        num_workers = self._num_workers()
        # inherited by the spawned workers, avoids CPU oversubscription
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(max(1, self.rqmt["cpu"] // num_workers))
        with ProcessPoolExecutor(
            num_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(self,),
        ) as pool:
            running = set()
            for key, stream in streams:
                # numpy: torch tensors would be passed through the limited shared memory
                running.add(pool.submit(_diarize_in_worker, key, stream.numpy()))
                if len(running) >= 2 * num_workers:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    yield from (future.result() for future in done)
            yield from (future.result() for future in as_completed(running))

    def _load_model(self):
        import functools
        import sys
        import types

        sys.path.insert(0, self.python_site_pkg.get_path())
        import torch
        from huggingface_hub import get_token
        from pyannote.audio import Pipeline

        if isinstance(self.diarization_model, tk.Path):
            pipeline = Pipeline.from_pretrained(self.diarization_model.get_path())
        else:
            pipeline = Pipeline.from_pretrained(self.diarization_model, token=get_token())
        pipeline = pipeline.to(torch.device("cuda"))
        assert pipeline._audio.sample_rate == self.sample_rate, pipeline._audio.sample_rate
        if not self.deduplicate_embeddings:
            return pipeline
        model = getattr(pipeline._embedding, "model_", None)
        assert hasattr(model, "resnet"), (
            f"embedding {type(pipeline._embedding).__name__} is no WeSpeaker ResNet, set deduplicate_embeddings=False"
        )
        embed = functools.partial(_embed, model.eval(), bf16=self.embedding_bf16)
        if self.compile_embedding:
            embed = torch.compile(embed, dynamic=False)
        pipeline.get_embeddings = types.MethodType(functools.partial(_get_embeddings, embed=embed), pipeline)
        return pipeline

    def _diarize(self, pipeline, stream) -> list[tuple[str, float, float]]:
        """
        :param stream: (1, T) at `sample_rate`
        :return: the diarized `(speaker, start, end)`
        """
        output = pipeline({"waveform": stream, "sample_rate": self.sample_rate})
        return [(str(speaker), float(turn.start), float(turn.end)) for turn, speaker in output.speaker_diarization]
