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
    status: Literal["ready"]
    mode: Literal["preference", "avoidance"]
    records: int
    good_records: int
    bad_records: int
    feature_dimension: int


class FeedbackPredictRequest(BaseModel):
    features: dict
    decision: dict


class FeedbackPredictResponse(BaseModel):
    ready: bool
    good_probability: float | None = None
    bad_probability: float | None = None
