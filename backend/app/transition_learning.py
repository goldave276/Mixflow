from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


STRATEGIES = (
    "beatmatch_blend",
    "eq_transition",
    "filter_sweep",
    "echo_out",
    "reverb_tail",
    "loop_transition",
    "wash_out",
    "vinyl_brake",
    "stutter_drop",
    "tempo_bridge",
    "riser_drop",
    "rhythmic_gate",
    "half_time_drop",
    "backspin_cut",
    "sub_swap_sculpt",
    "echo_freeze_throw",
    "crossfade",
    "energy_lift",
    "energy_drop",
    "instant_cut",
    "intro_skip",
    "outro_shorten",
    "silence_removal",
    "no_transition",
)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def transition_features(features: dict[str, Any], decision: dict[str, Any]) -> np.ndarray:
    """Map the feedback contract used by src/ into a stable backend vector."""
    numeric = np.asarray(
        [
            _number(features.get("fromBpm")) / 200.0,
            _number(features.get("toBpm")) / 200.0,
            _number(features.get("diffRatio")),
            _number(features.get("octaveScale"), 1.0) / 2.0,
            _number(features.get("camelotCompat")),
            _number(features.get("fromEnergy")),
            _number(features.get("toEnergy")),
            _number(features.get("energyDelta")),
            _number(features.get("fromVocalRatio")),
            _number(features.get("toVocalRatio")),
            _number(features.get("vocalCollisionProb")),
            _number(features.get("acousticAvg")),
            _number(features.get("danceAvg")),
            _number(features.get("dynamicAvg")) / 20.0,
            _number(features.get("fromDurationSec")) / 600.0,
            _number(features.get("toDurationSec")) / 600.0,
            _number(decision.get("bars")) / 32.0,
            _number(decision.get("durationSec")) / 60.0,
            _number(decision.get("triggerFraction")),
            _number(decision.get("entrySec")) / 60.0,
            _number(decision.get("targetPlaybackRate"), 1.0),
            1.0 if bool(decision.get("hasLoop")) else 0.0,
        ],
        dtype=np.float32,
    )
    strategy = str(decision.get("strategy", ""))
    one_hot = np.asarray([1.0 if strategy == item else 0.0 for item in STRATEGIES], dtype=np.float32)
    return np.concatenate([numeric, one_hot])


class TransitionPreferenceModel:
    """Learns directly from the transition feedback JSONL emitted by src/."""

    def __init__(self, state_path: Path | None = None) -> None:
        self._model: LogisticRegression | None = None
        self._dimension: int | None = None
        self._bad_centroid: np.ndarray | None = None
        self._bad_scale: np.ndarray | None = None
        self._state_path = state_path
        self._load()

    @property
    def ready(self) -> bool:
        return self._model is not None or self._bad_centroid is not None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            return len(STRATEGIES) + 22
        return self._dimension

    def fit(self, records: list[dict[str, Any]]) -> tuple[int, int, str]:
        labels = [str(record.get("rating", "")) for record in records]
        if any(label not in {"good", "bad"} for label in labels):
            raise ValueError("Chaque feedback doit avoir une note good ou bad")
        if any(
            not isinstance(record.get("features"), dict)
            or not isinstance(record.get("decision"), dict)
            for record in records
        ):
            raise ValueError("Chaque feedback doit contenir features et decision")
        matrix = np.vstack(
            [
                transition_features(
                    record.get("features", {}),
                    record.get("decision", {}),
                )
                for record in records
            ]
        )
        self._dimension = int(matrix.shape[1])
        good_count = labels.count("good")
        bad_count = labels.count("bad")
        self._bad_centroid = None
        self._bad_scale = None
        if good_count > 0 and bad_count > 0:
            self._model = LogisticRegression(max_iter=1000, class_weight="balanced")
            self._model.fit(matrix, np.asarray(labels))
            mode = "preference"
        else:
            # Des retours négatifs seuls restent exploitables : on mémorise la
            # zone de l'espace de décision à éviter au lieu d'inventer des
            # exemples positifs.
            bad_matrix = matrix[np.asarray(labels) == "bad"]
            self._model = None
            self._bad_centroid = np.mean(bad_matrix, axis=0)
            self._bad_scale = np.std(bad_matrix, axis=0) + 0.15
            mode = "avoidance"
        self._save()
        return good_count, bad_count, mode

    def predict(
        self,
        features: dict[str, Any],
        decision: dict[str, Any],
    ) -> tuple[float, float]:
        vector = transition_features(features, decision)
        if self._model is not None:
            probabilities = self._model.predict_proba(vector.reshape(1, -1))[0]
            scores = dict(zip(self._model.classes_, probabilities, strict=True))
            return float(scores.get("good", 0.0)), float(scores.get("bad", 0.0))
        if self._bad_centroid is None or self._bad_scale is None:
            raise RuntimeError("Le modèle de transitions n'est pas entraîné")
        normalized_distance = float(
            np.mean(np.abs(vector - self._bad_centroid) / self._bad_scale)
        )
        bad_probability = 0.5 + 0.5 * float(np.exp(-normalized_distance))
        return 1.0 - bad_probability, bad_probability

    def _save(self) -> None:
        if self._state_path is None or self._model is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dimension": self._dimension,
            "mode": "preference" if self._model is not None else "avoidance",
            "classes": self._model.classes_.tolist() if self._model is not None else None,
            "coef": self._model.coef_.tolist() if self._model is not None else None,
            "intercept": self._model.intercept_.tolist() if self._model is not None else None,
            "bad_centroid": self._bad_centroid.tolist() if self._bad_centroid is not None else None,
            "bad_scale": self._bad_scale.tolist() if self._bad_scale is not None else None,
        }
        self._state_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            self._dimension = int(payload["dimension"])
            if payload.get("mode") == "avoidance":
                self._model = None
                self._bad_centroid = np.asarray(payload["bad_centroid"], dtype=np.float64)
                self._bad_scale = np.asarray(payload["bad_scale"], dtype=np.float64)
            else:
                model = LogisticRegression(max_iter=1000, class_weight="balanced")
                model.classes_ = np.asarray(payload["classes"])
                model.coef_ = np.asarray(payload["coef"], dtype=np.float64)
                model.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
                model.n_features_in_ = self._dimension
                self._model = model
                self._bad_centroid = None
                self._bad_scale = None
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            self._model = None
            self._dimension = None
            self._bad_centroid = None
            self._bad_scale = None
