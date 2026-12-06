from typing import Literal

from pydantic import BaseModel, Field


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
    strategy: str
    bars: int = Field(ge=2, le=32)
    duration_sec: float = Field(gt=0)
    outgoing_start_sec: float = Field(ge=0)
    incoming_start_sec: float = Field(ge=0)
    target_playback_rate: float = Field(gt=0.5, lt=2.0)
    echo_delay_sec: float = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    vocal_collision_probability: float | None = Field(default=None, ge=0, le=1)
    reason: str = ""
    actions: list[dict] = Field(default_factory=list)
    choreography: dict | None = None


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


class DuelGenerateResponse(BaseModel):
    duel_id: str
    pair: str
    mode: Literal["stems", "stereo"]
    preview_a_url: str
    preview_b_url: str
    score_a: float
    score_b: float
    vocal_overlap_a: float
    vocal_overlap_b: float
    features_a: list[float]
    features_b: list[float]
    description_a: str | None = None
    description_b: str | None = None


class DuelVoteRequest(BaseModel):
    pair: str = Field(min_length=1)
    features_a: list[float] = Field(min_length=14, max_length=17)
    features_b: list[float] = Field(min_length=14, max_length=17)
    winner: Literal["a", "b", "tie"]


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
