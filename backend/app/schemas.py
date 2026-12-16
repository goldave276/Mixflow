import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


TransitionStrategy = Literal[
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
]


class SegmentFeatures(BaseModel):
    index: int
    start_sec: float
    end_sec: float
    rms_db: float
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_hz: float
    zero_crossing_rate: float
    onset_strength: float
    mfcc_mean: list[float]
    chroma_mean: list[float]
    embedding: list[float] | None = None


class AcousticSummary(BaseModel):
    duration_sec: float
    sample_rate: int
    channels: int = 1
    rms_db: float
    peak_db: float
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_hz: float
    zero_crossing_rate: float
    mfcc_mean: list[float]
    chroma_mean: list[float]


class AnalyzeResponse(BaseModel):
    track_id: str
    model_id: str | None
    embedding_dimension: int
    embedding: list[float] | None
    acoustic: AcousticSummary
    segments: list[SegmentFeatures]


class TransitionPlanPayload(BaseModel):
    """Canonical plan chosen by the TypeScript DJ Brain.

    The renderer accepts the plan as data rather than recomputing a second
    transition. Extra DSP details remain available for the next renderer
    adapters through `actions` and `choreography`.
    """

    schema_version: Literal["mixflow.transition-plan.v1"] = Field(alias="schema")
    from_deck: Literal["A", "B"]
    to_deck: Literal["A", "B"]
    strategy: TransitionStrategy
    bars: int = Field(ge=2, le=64)
    duration_sec: float = Field(gt=0)
    outgoing_start_sec: float = Field(ge=0)
    incoming_start_sec: float = Field(ge=0)
    target_playback_rate: float = Field(ge=0.5, le=2.0)
    echo_delay_sec: float = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    vocal_collision_probability: float | None = Field(default=None, ge=0, le=1)
    reason: str = ""
    actions: list[dict] = Field(default_factory=list)
    choreography: dict | None = None

    @model_validator(mode="after")
    def validate_decks(self) -> "TransitionPlanPayload":
        if self.from_deck == self.to_deck:
            raise ValueError("from_deck et to_deck doivent être différents")
        return self

    @field_validator("actions")
    @classmethod
    def validate_actions(cls, actions: list[dict]) -> list[dict]:
        bounds: dict[str, dict[str, tuple[float, float]]] = {
            "set-gain": {"value": (0.0, 1.5)},
            "set-eq": {"lowDb": (-36.0, 36.0), "midDb": (-36.0, 36.0), "highDb": (-36.0, 36.0)},
            "set-filter": {"hz": (20.0, 22050.0), "q": (0.1, 20.0)},
            "set-playback-rate": {"value": (0.5, 2.0)},
            "set-echo": {"send": (0.0, 1.0), "delaySec": (0.0, 2.0)},
            "set-reverb": {"send": (0.0, 1.0)},
            "start-loop": {"startSec": (0.0, 86400.0), "endSec": (0.0, 86400.0)},
        }
        simple_types = {"start-deck", "cut-deck"}
        for index, action in enumerate(actions):
            action_type = action.get("type")
            prefix = f"actions[{index}]"
            if not isinstance(action_type, str) or (action_type not in bounds and action_type not in simple_types):
                raise ValueError(f"Type d'action invalide: {prefix}.type")
            if action.get("deck") not in ("A", "B"):
                raise ValueError(f"Deck d'action invalide: {prefix}.deck")
            at_sec = action.get("atSec")
            if not isinstance(at_sec, (int, float)) or isinstance(at_sec, bool) or not math.isfinite(float(at_sec)) or not 0 <= float(at_sec) <= 86400:
                raise ValueError(f"Temps d'action invalide: {prefix}.atSec")
            if action_type == "set-filter" and action.get("mode") not in ("lowpass", "highpass"):
                raise ValueError(f"Mode de filtre invalide: {prefix}.mode")
            for field, (minimum, maximum) in bounds.get(action_type, {}).items():
                value = action.get(field)
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not minimum <= float(value) <= maximum:
                    raise ValueError(f"Valeur d'action invalide: {prefix}.{field}")
            if action_type == "start-loop" and float(action["endSec"]) <= float(action["startSec"]):
                raise ValueError(f"Fenêtre de boucle invalide: {prefix}")
        return actions


class RenderPreviewResponse(BaseModel):
    preview_id: str
    preview_url: str
    output_path: str
    bpm_a: float
    bpm_b: float
    stretch_rate_b: float
    transition_sec: float
    bars: int
    start_a_sec: float
    start_b_sec: float
    candidates_evaluated: int
    selected_profile: str
    plan_applied: bool = False
    transition_plan: TransitionPlanPayload | None = None
    bridge_start_a_sec: float | None = None
    bridge_resume_b_sec: float | None = None
    bridge_duration_sec: float | None = None
    stem_fallback_reason: str | None = None


class HealthResponse(BaseModel):
    service: Literal["ok"]
    model_id: str
    model_status: Literal["not_loaded", "loading", "ready", "error"]


class ExampleResponse(BaseModel):
    example_id: str
    filename: str
    label: str
    role: Literal["sound", "transition", "segment"]
    source: str | None = None
    notes: str | None = None


class PairPreferenceExample(BaseModel):
    left_embedding: list[float]
    right_embedding: list[float]
    label: Literal["good", "bad"]


class PreferenceTrainRequest(BaseModel):
    examples: list[PairPreferenceExample] = Field(min_length=4)


class PreferenceTrainResponse(BaseModel):
    status: Literal["ready"]
    examples: int
    embedding_dimension: int


class PreferencePredictRequest(BaseModel):
    left_embedding: list[float]
    right_embedding: list[float]


class PreferencePredictResponse(BaseModel):
    good_probability: float
    bad_probability: float


class FeedbackTrainRequest(BaseModel):
    records: list[dict] = Field(min_length=4)


class FeedbackTrainResponse(BaseModel):
    status: Literal["ready", "pending"]
    mode: Literal["preference", "avoidance"]
    submitted_records: int
    records: int
    good_records: int
    bad_records: int
    feature_dimension: int
    dataset_records: int = 0
    model_id: str
    model_version: Literal["mixflow.transition-model.v1"]
    trained_at: str
    dataset_digest: str
    published: bool
    strategy_count: int
    cv_roc_auc: float | None = None
    cv_f1_bad: float | None = None
    evaluation_folds: int = 0


class FeedbackStatusResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    mode: Literal["preference", "avoidance"] | None = None
    records: int = 0
    good_records: int = 0
    bad_records: int = 0
    feature_dimension: int
    model_id: str | None = None
    model_version: Literal["mixflow.transition-model.v1"] | None = None
    trained_at: str | None = None
    dataset_digest: str | None = None
    published: bool = False
    strategy_count: int = 0
    cv_roc_auc: float | None = None
    cv_f1_bad: float | None = None
    evaluation_folds: int = 0


class FeedbackPredictRequest(BaseModel):
    features: dict
    decision: dict


class FeedbackPredictResponse(BaseModel):
    ready: bool
    good_probability: float | None = None
    bad_probability: float | None = None
    innovation_score: float | None = None


class DuelStatusResponse(BaseModel):
    taste_ready: bool
    duel_count: int
    policy_ready: bool
    experience_count: int
    stems_available: bool


def _validate_finite_features(values: list[float]) -> list[float]:
    """Vérifie que chaque composante d'un vecteur de features est finie (ni NaN ni Inf)."""
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise ValueError(f"Feature non finie à l'indice {index}")
    return values


DuelReasonTag = Literal[
    "entree_trop_longue",
    "voix_decalee",
    "drums_decales",
    "basses_empilees",
    "trop_de_superposition",
    "coupe_brutale",
    "artefacts_stems",
    "juste_un_crossfade",
    "relais_reussi",
]


class DuelGenerateResponse(BaseModel):
    duel_id: str
    pair: str
    mode: Literal["stems", "stereo"]
    bars: int = Field(ge=2, le=64)
    duration_sec: float = Field(gt=0)
    risk: int = Field(ge=0, le=100)
    preview_a_url: str
    preview_b_url: str
    score_a: float
    score_b: float
    vocal_overlap_a: float
    vocal_overlap_b: float
    archetype_a: str
    archetype_b: str
    features_a: list[float] = Field(min_length=21, max_length=21)
    features_b: list[float] = Field(min_length=21, max_length=21)

    @field_validator("features_a", "features_b")
    @classmethod
    def validate_features_finite(cls, values: list[float]) -> list[float]:
        """Rejette toute valeur NaN ou Inf dans les vecteurs de sortie 21D."""
        return _validate_finite_features(values)


class DuelVoteRequest(BaseModel):
    pair: str = Field(min_length=1)
    duel_id: str | None = None
    # Contrat canonique 21D : 6 métriques physiques + 12 axes StemAction + 3 empreintes créatives.
    features_a: list[float] = Field(min_length=21, max_length=21)
    features_b: list[float] = Field(min_length=21, max_length=21)
    winner: Literal["a", "b", "tie", "neither"]
    rating: int | None = Field(default=None, ge=1, le=10)
    comment: str = Field(default="", max_length=4000)
    archetype_a: str | None = Field(default=None, max_length=64)
    archetype_b: str | None = Field(default=None, max_length=64)
    reason_tags: list[DuelReasonTag] = Field(default_factory=list, max_length=9)

    @field_validator("features_a", "features_b")
    @classmethod
    def validate_features_finite(cls, values: list[float]) -> list[float]:
        """Rejette toute valeur NaN ou Inf dans les vecteurs de vote 21D."""
        return _validate_finite_features(values)


class OnlineTrackPayload(BaseModel):
    provider: Literal["audius", "jamendo", "freesound"]
    track_id: str
    title: str
    artist: str
    duration_sec: float
    genre: str | None = None
    bpm: float | None = None
    license: str
    stream_url: str
    artwork_url: str | None = None
    source_url: str | None = None
    mime_type: str = "audio/mpeg"


class OnlineLibrarySearchResponse(BaseModel):
    query: str
    providers_enabled: list[Literal["audius", "jamendo", "freesound"]]
    items: list[OnlineTrackPayload]
