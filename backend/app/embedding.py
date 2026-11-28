from __future__ import annotations

from threading import Lock

import numpy as np


class AudioEmbeddingModel:
    """Lazy CLAP audio encoder.

    CLAP is the listening model. It turns waveform windows into learned audio
    representations; it is intentionally separate from the future model that
    will learn which mix outcome humans prefer.
    """

    def __init__(self, model_id: str, local_files_only: bool = False) -> None:
        self.model_id = model_id
        self.local_files_only = local_files_only
        self._processor = None
        self._model = None
        self._status = "not_loaded"
        self._lock = Lock()

    @property
    def status(self) -> str:
        return self._status

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._status = "loading"
            try:
                from transformers import AutoProcessor, ClapModel

                self._processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    local_files_only=self.local_files_only,
                )
                self._model = ClapModel.from_pretrained(
                    self.model_id,
                    local_files_only=self.local_files_only,
                )
                self._model.eval()
                self._status = "ready"
            except Exception:
                self._status = "error"
                raise

    def encode(self, windows: list[np.ndarray], sample_rate: int) -> list[list[float]]:
        self._load()
        import torch

        assert self._processor is not None
        assert self._model is not None
        embeddings: list[list[float]] = []
        with torch.inference_mode():
            for window in windows:
                inputs = self._processor(
                    audio=window,
                    sampling_rate=sample_rate,
                    return_tensors="pt",
                )
                output = self._model.get_audio_features(**inputs)
                vector = output.pooler_output.detach().cpu().numpy().astype(np.float32).reshape(-1)
                norm = float(np.linalg.norm(vector))
                if norm > 0:
                    vector = vector / norm
                embeddings.append([float(item) for item in vector])
        return embeddings
