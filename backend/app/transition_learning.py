from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import FEEDBACK_RATINGS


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

MODEL_SCHEMA = "mixflow.transition-model.v1"
MIN_PUBLISHED_RECORDS = 150
MIN_PUBLISHED_BAD_RECORDS = 30
MIN_PUBLISHED_STRATEGIES = 3

RATING_TO_BINARY = {
    "signature": "good",
    "clean": "good",
    "needs_work": "bad",
    "avoid": "bad",
    # Compatibilité avec les données v1.
    "good": "good",
    "bad": "bad",
}


def _binary_rating(record: dict[str, Any]) -> str:
    rating = str(record.get("rating", ""))
    if rating not in FEEDBACK_RATINGS:
        raise ValueError("Note DJ inconnue")
    return RATING_TO_BINARY[rating]


def _rating_weight(record: dict[str, Any]) -> float:
    """Weight the human signal without leaking it into the feature vector."""
    rating = str(record.get("rating", ""))
    default_weights = {
        "signature": 1.35,
        "clean": 1.0,
        "needs_work": 1.0,
        "avoid": 1.2,
        "good": 1.0,
        "bad": 1.0,
    }
    base = default_weights.get(rating, 1.0)
    assessment = record.get("assessment")
    if isinstance(assessment, dict):
        quality = _number(assessment.get("quality"), 0.5)
        innovation = _number(
            assessment.get("innovation", assessment.get("creativity")),
            0.5,
        )
        base *= float(np.clip(0.75 + 0.45 * (0.7 * quality + 0.3 * innovation), 0.75, 1.25))
    return float(np.clip(base, 0.5, 2.0))


def _innovation_target(record: dict[str, Any]) -> float:
    assessment = record.get("assessment")
    if isinstance(assessment, dict):
        value = assessment.get("innovation", assessment.get("creativity"))
        if value is not None:
            return float(np.clip(_number(value, 0.5), 0.0, 1.0))
    return {
        "signature": 1.0,
        "clean": 0.42,
        "needs_work": 0.68,
        "avoid": 0.05,
        "good": 0.42,
        "bad": 0.05,
    }.get(str(record.get("rating", "")), 0.5)


def dataset_digest(records: list[dict[str, Any]]) -> str:
    canonical = "\n".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in sorted(records, key=lambda record: str(record.get("id", "")))
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


def _evaluation_group(record: dict[str, Any]) -> str:
    features = record.get("features", {})
    if not isinstance(features, dict):
        features = {}
    return "|".join(
        str(features.get(field, ""))
        for field in ("fromBpm", "toBpm", "fromDurationSec", "toDurationSec")
    )


def evaluate_transition_records(
    records: list[dict[str, Any]],
) -> dict[str, float | int] | None:
    """Evaluate the preference model without mixing a pair across folds."""
    if len(records) < 10:
        return None
    labels = np.asarray([_binary_rating(record) for record in records])
    if set(labels.tolist()) != {"good", "bad"}:
        return None
    matrix = np.vstack(
        [
            transition_features(record.get("features", {}), record.get("decision", {}))
            for record in records
        ]
    )
    groups = np.asarray([_evaluation_group(record) for record in records])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores = np.full(len(records), np.nan, dtype=np.float64)
    try:
        for train_indices, test_indices in splitter.split(matrix, labels, groups):
            fold_model = LogisticRegression(max_iter=1000, class_weight="balanced")
            weights = np.asarray([_rating_weight(record) for record in records], dtype=np.float64)
            fold_model.fit(
                matrix[train_indices],
                labels[train_indices],
                sample_weight=weights[train_indices],
            )
            probabilities = fold_model.predict_proba(matrix[test_indices])
            good_index = int(np.flatnonzero(fold_model.classes_ == "good")[0])
            scores[test_indices] = probabilities[:, good_index]
        if np.isnan(scores).any():
            return None
        good_labels = labels == "good"
        bad_labels = labels == "bad"
        bad_predictions = scores < 0.5
        return {
            "cv_roc_auc": float(roc_auc_score(good_labels, scores)),
            "cv_f1_bad": float(f1_score(bad_labels, bad_predictions, zero_division=0)),
            "evaluation_folds": 5,
        }
    except (IndexError, ValueError):
        return None


class TransitionPreferenceModel:
    """Learns directly from the transition feedback JSONL emitted by src/."""

    def __init__(self, state_path: Path | None = None) -> None:
        self._model: LogisticRegression | None = None
        self._dimension: int | None = None
        self._bad_centroid: np.ndarray | None = None
        self._bad_scale: np.ndarray | None = None
        self._innovation_coef: np.ndarray | None = None
        self._innovation_intercept: float | None = None
        self._mode: str | None = None
        self._records = 0
        self._good_records = 0
        self._bad_records = 0
        self._strategy_count = 0
        self._cv_roc_auc: float | None = None
        self._cv_f1_bad: float | None = None
        self._evaluation_folds = 0
        self._artifact_id: str | None = None
        self._trained_at: str | None = None
        self._dataset_digest: str | None = None
        self._state_path = state_path
        self._load()

    @property
    def ready(self) -> bool:
        return self._model is not None or self._bad_centroid is not None

    @property
    def published(self) -> bool:
        return (
            self.ready
            and self._records >= MIN_PUBLISHED_RECORDS
            and self._bad_records >= MIN_PUBLISHED_BAD_RECORDS
            and self._strategy_count >= MIN_PUBLISHED_STRATEGIES
            and self._cv_roc_auc is not None
            and self._cv_f1_bad is not None
        )

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            return len(STRATEGIES) + 22
        return self._dimension

    @property
    def mode(self) -> str | None:
        return self._mode if self.ready else None

    @property
    def records(self) -> int:
        return self._records if self.ready else 0

    @property
    def good_records(self) -> int:
        return self._good_records if self.ready else 0

    @property
    def bad_records(self) -> int:
        return self._bad_records if self.ready else 0

    @property
    def strategy_count(self) -> int:
        return self._strategy_count if self.ready else 0

    @property
    def artifact_id(self) -> str | None:
        return self._artifact_id if self.ready else None

    @property
    def model_version(self) -> str:
        return MODEL_SCHEMA

    @property
    def trained_at(self) -> str | None:
        return self._trained_at if self.ready else None

    @property
    def dataset_hash(self) -> str | None:
        return self._dataset_digest if self.ready else None

    @property
    def cv_roc_auc(self) -> float | None:
        return self._cv_roc_auc if self.ready else None

    @property
    def cv_f1_bad(self) -> float | None:
        return self._cv_f1_bad if self.ready else None

    @property
    def innovation_ready(self) -> bool:
        return self._innovation_coef is not None and self._innovation_intercept is not None

    @property
    def evaluation_folds(self) -> int:
        return self._evaluation_folds if self.ready else 0

    def _set_evaluation(self, records: list[dict[str, Any]]) -> None:
        evaluation = evaluate_transition_records(records)
        self._cv_roc_auc = (
            float(evaluation["cv_roc_auc"]) if evaluation is not None else None
        )
        self._cv_f1_bad = (
            float(evaluation["cv_f1_bad"]) if evaluation is not None else None
        )
        self._evaluation_folds = (
            int(evaluation["evaluation_folds"]) if evaluation is not None else 0
        )

    def _refresh_artifact_metadata(self, records: list[dict[str, Any]]) -> None:
        digest = dataset_digest(records)
        self._dataset_digest = digest
        self._artifact_id = f"transition-feedback-{digest[:16]}"
        self._trained_at = datetime.now(timezone.utc).isoformat()

    def set_dataset_counts(self, records: list[dict[str, Any]]) -> None:
        """Hydrate metrics for a model state created by an older serializer."""
        if not self.ready:
            return
        self._records = len(records)
        self._good_records = sum(_binary_rating(record) == "good" for record in records)
        self._bad_records = sum(_binary_rating(record) == "bad" for record in records)
        self._strategy_count = len(
            {
                str(record.get("decision", {}).get("strategy"))
                for record in records
                if isinstance(record.get("decision"), dict)
                and record.get("decision", {}).get("strategy")
            }
        )
        self._set_evaluation(records)
        if self._artifact_id is None or self._dataset_digest is None:
            self._refresh_artifact_metadata(records)
        self._save()

    def fit(self, records: list[dict[str, Any]]) -> tuple[int, int, str]:
        labels = [_binary_rating(record) for record in records]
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
        self._records = len(records)
        self._good_records = good_count
        self._bad_records = bad_count
        self._strategy_count = len(
            {
                str(record.get("decision", {}).get("strategy"))
                for record in records
                if isinstance(record.get("decision"), dict)
                and record.get("decision", {}).get("strategy")
            }
        )
        self._set_evaluation(records)
        self._refresh_artifact_metadata(records)
        weights = np.asarray([_rating_weight(record) for record in records], dtype=np.float64)
        innovation_model = Ridge(alpha=1.5)
        innovation_model.fit(
            matrix,
            np.asarray([_innovation_target(record) for record in records], dtype=np.float64),
            sample_weight=weights,
        )
        self._innovation_coef = np.asarray(innovation_model.coef_, dtype=np.float64)
        self._innovation_intercept = float(innovation_model.intercept_)
        self._bad_centroid = None
        self._bad_scale = None
        if good_count > 0 and bad_count > 0:
            self._model = LogisticRegression(max_iter=1000, class_weight="balanced")
            self._model.fit(matrix, np.asarray(labels), sample_weight=weights)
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
        self._mode = mode
        self._save()
        return good_count, bad_count, mode

    def predict_innovation(
        self,
        features: dict[str, Any],
        decision: dict[str, Any],
    ) -> float | None:
        if not self.innovation_ready:
            return None
        vector = transition_features(features, decision)
        if vector.shape[0] != self._innovation_coef.shape[0]:
            return None
        score = float(vector @ self._innovation_coef + self._innovation_intercept)
        return float(np.clip(score, 0.0, 1.0))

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
        if self._state_path is None or not self.ready:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dimension": self._dimension,
            "mode": self._mode,
            "records": self._records,
            "good_records": self._good_records,
            "bad_records": self._bad_records,
            "strategy_count": self._strategy_count,
            "cv_roc_auc": self._cv_roc_auc,
            "cv_f1_bad": self._cv_f1_bad,
            "evaluation_folds": self._evaluation_folds,
            "artifact_id": self._artifact_id,
            "model_version": MODEL_SCHEMA,
            "trained_at": self._trained_at,
            "dataset_digest": self._dataset_digest,
            "classes": self._model.classes_.tolist() if self._model is not None else None,
            "coef": self._model.coef_.tolist() if self._model is not None else None,
            "intercept": self._model.intercept_.tolist() if self._model is not None else None,
            "bad_centroid": self._bad_centroid.tolist() if self._bad_centroid is not None else None,
            "bad_scale": self._bad_scale.tolist() if self._bad_scale is not None else None,
            "innovation_coef": self._innovation_coef.tolist() if self._innovation_coef is not None else None,
            "innovation_intercept": self._innovation_intercept,
        }
        self._state_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            self._dimension = int(payload["dimension"])
            stored_version = payload.get("model_version")
            if stored_version not in {None, MODEL_SCHEMA}:
                raise ValueError("Version de modèle de transition inconnue")
            self._mode = str(payload.get("mode") or "preference")
            self._records = int(payload.get("records") or 0)
            self._good_records = int(payload.get("good_records") or 0)
            self._bad_records = int(payload.get("bad_records") or 0)
            self._strategy_count = int(payload.get("strategy_count") or 0)
            self._cv_roc_auc = (
                float(payload["cv_roc_auc"])
                if payload.get("cv_roc_auc") is not None
                else None
            )
            self._cv_f1_bad = (
                float(payload["cv_f1_bad"])
                if payload.get("cv_f1_bad") is not None
                else None
            )
            self._evaluation_folds = int(payload.get("evaluation_folds") or 0)
            self._artifact_id = payload.get("artifact_id")
            self._trained_at = payload.get("trained_at")
            self._dataset_digest = payload.get("dataset_digest")
            innovation_coef = payload.get("innovation_coef")
            self._innovation_coef = (
                np.asarray(innovation_coef, dtype=np.float64)
                if innovation_coef is not None
                else None
            )
            self._innovation_intercept = (
                float(payload["innovation_intercept"])
                if payload.get("innovation_intercept") is not None
                else None
            )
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
            self._innovation_coef = None
            self._innovation_intercept = None
            self._mode = None
            self._records = 0
            self._good_records = 0
            self._bad_records = 0
            self._strategy_count = 0
            self._cv_roc_auc = None
            self._cv_f1_bad = None
            self._evaluation_folds = 0
            self._artifact_id = None
            self._trained_at = None
            self._dataset_digest = None
