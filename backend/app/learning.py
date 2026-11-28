from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .schemas import PairPreferenceExample


def pair_features(left: list[float], right: list[float]) -> np.ndarray:
    if len(left) == 0 or len(left) != len(right):
        raise ValueError("Les deux embeddings doivent avoir la même dimension non vide")
    left_array = np.asarray(left, dtype=np.float32)
    right_array = np.asarray(right, dtype=np.float32)
    return np.concatenate(
        [left_array, right_array, np.abs(left_array - right_array), left_array * right_array]
    )


class PairPreferenceModel:
    """Small trainable model for human preference, not a transition recipe.

    The frozen CLAP encoder describes what is in the audio. This model learns
    from the user's good/bad examples which relationship between two sounds is
    preferred. It cannot be fitted honestly until both labels are present.
    """

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None
        self._dimension: int | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            raise RuntimeError("Le modèle de préférence n'est pas entraîné")
        return self._dimension

    def fit(self, examples: list[PairPreferenceExample]) -> None:
        labels = [example.label for example in examples]
        if len(set(labels)) < 2:
            raise ValueError("Il faut au moins un exemple good et un exemple bad")
        self._dimension = len(examples[0].left_embedding)
        matrix = np.vstack(
            [pair_features(example.left_embedding, example.right_embedding) for example in examples]
        )
        if any(
            len(example.left_embedding) != self._dimension
            or len(example.right_embedding) != self._dimension
            for example in examples
        ):
            raise ValueError("Tous les embeddings doivent avoir la même dimension")
        self._model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self._model.fit(matrix, np.asarray(labels))

    def predict(self, left: list[float], right: list[float]) -> tuple[float, float]:
        if self._model is None:
            raise RuntimeError("Le modèle de préférence n'est pas entraîné")
        if len(left) != self.dimension or len(right) != self.dimension:
            raise ValueError("Dimension d'embedding inattendue")
        probabilities = self._model.predict_proba(
            pair_features(left, right).reshape(1, -1)
        )[0]
        scores = dict(zip(self._model.classes_, probabilities, strict=True))
        return float(scores.get("good", 0.0)), float(scores.get("bad", 0.0))
