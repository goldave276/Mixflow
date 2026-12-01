from __future__ import annotations

import tempfile
from uuid import uuid4
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .audio import AudioDecodeError, analyze_audio_file
from .config import settings
from .dataset import ExampleStore, TransitionFeedbackStore
from .embedding import AudioEmbeddingModel
from .learning import PairPreferenceModel
from .renderer import RenderError, render_preview
from .transition_learning import TransitionPreferenceModel
from .schemas import (
    AnalyzeResponse,
    ExampleResponse,
    HealthResponse,
    PreferencePredictRequest,
    PreferencePredictResponse,
    PreferenceTrainRequest,
    PreferenceTrainResponse,
    RenderPreviewResponse,
    FeedbackPredictRequest,
    FeedbackPredictResponse,
    FeedbackStatusResponse,
    FeedbackTrainRequest,
    FeedbackTrainResponse,
    TransitionPlanPayload,
)


app = FastAPI(
    title="MixFlow Audio Intelligence",
    version="0.1.0",
    description=(
        "Waveform understanding and learned audio representations. "
        "It can also audition a data-driven AutoMix preview from two tracks."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
embedding_model = AudioEmbeddingModel(
    settings.model_id,
    local_files_only=settings.model_local_only,
)
example_store = ExampleStore(settings.examples_dir)
feedback_store = TransitionFeedbackStore(settings.transition_dataset_path)
preference_model = PairPreferenceModel()
transition_preference_model = TransitionPreferenceModel(settings.transition_model_path)

# Hydrate les métriques d'un modèle créé avant leur ajout au fichier d'état,
# sans relancer un entraînement au démarrage du service.
stored_feedback = feedback_store.load()
if (
    transition_preference_model.ready
    and stored_feedback
    and (
        transition_preference_model.records == 0
        or transition_preference_model.artifact_id is None
        or transition_preference_model.strategy_count == 0
        or transition_preference_model.evaluation_folds == 0
    )
):
    transition_preference_model.set_dataset_counts(stored_feedback)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        service="ok",
        model_id=settings.model_id,
        model_status=embedding_model.status,  # type: ignore[arg-type]
    )


@app.get("/v1/model")
def model_info() -> dict[str, str]:
    return {
        "model_id": settings.model_id,
        "status": embedding_model.status,
        "purpose": "waveform-to-embedding listening model",
    }


async def _save_upload_to_temp(file: UploadFile) -> Path:
    suffix = Path(file.filename or "audio.bin").suffix.lower()
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    total = 0
    try:
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > settings.max_upload_bytes:
                raise HTTPException(status_code=413, detail="Fichier audio trop volumineux")
            temp.write(chunk)
        temp.close()
        return Path(temp.name)
    except Exception:
        temp.close()
        Path(temp.name).unlink(missing_ok=True)
        raise


@app.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze(
    file: UploadFile = File(...),
    include_embedding: bool = Query(True),
) -> AnalyzeResponse:
    # Par défaut, l'API reste une analyse acoustique légère. Le modèle CLAP
    # ne peut être activé que volontairement sur une instance dimensionnée.
    include_embedding = include_embedding and settings.enable_audio_embeddings
    temp_path = await _save_upload_to_temp(file)
    try:
        result = await run_in_threadpool(
            analyze_audio_file,
            temp_path,
            settings.sample_rate,
            embedding_model if include_embedding else None,
            include_embedding,
        )
        return AnalyzeResponse.model_validate(result)
    except (AudioDecodeError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/v1/render-preview", response_model=RenderPreviewResponse)
async def render_preview_endpoint(
    track_a: UploadFile = File(...),
    track_b: UploadFile = File(...),
    bars: int = Query(16, ge=2, le=32),
    max_stretch: float = Query(0.08, ge=0.0, le=0.2),
    preference_good_probability: float | None = Query(None, ge=0.0, le=1.0),
    transition_plan: str | None = Form(None),
) -> RenderPreviewResponse:
    temp_a: Path | None = None
    temp_b: Path | None = None
    preview_id = uuid4().hex
    output_path = settings.previews_dir / f"{preview_id}.wav"
    plan_payload: TransitionPlanPayload | None = None
    if transition_plan:
        try:
            plan_payload = TransitionPlanPayload.model_validate_json(transition_plan)
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=f"Contrat de transition invalide : {error}",
            ) from error
    try:
        temp_a = await _save_upload_to_temp(track_a)
        temp_b = await _save_upload_to_temp(track_b)
        report = await run_in_threadpool(
            render_preview,
            temp_a,
            temp_b,
            output_path,
            bars,
            settings.render_sample_rate,
            max_stretch,
            preference_good_probability=preference_good_probability,
            transition_plan=(
                plan_payload.model_dump(by_alias=True)
                if plan_payload is not None
                else None
            ),
        )
    except (AudioDecodeError, OSError, RenderError, ValueError) as error:
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        if temp_a is not None:
            temp_a.unlink(missing_ok=True)
        if temp_b is not None:
            temp_b.unlink(missing_ok=True)
    return RenderPreviewResponse(
        preview_id=preview_id,
        preview_url=f"/v1/previews/{preview_id}",
        output_path=report.output_path,
        bpm_a=report.bpm_a,
        bpm_b=report.bpm_b,
        stretch_rate_b=report.stretch_rate_b,
        transition_sec=report.transition_sec,
        bars=report.bars,
        start_a_sec=report.start_a_sec,
        start_b_sec=report.start_b_sec,
        candidates_evaluated=report.candidates_evaluated,
        selected_profile=report.selected_profile,
        plan_applied=plan_payload is not None,
        transition_plan=(
            TransitionPlanPayload.model_validate(report.transition_plan)
            if report.transition_plan is not None
            else None
        ),
    )


@app.post("/v1/feedback/train", response_model=FeedbackTrainResponse)
async def train_transition_feedback(payload: FeedbackTrainRequest) -> FeedbackTrainResponse:
    try:
        merged_records = await run_in_threadpool(feedback_store.merge, payload.records)
        _good, _bad, mode = await run_in_threadpool(
            transition_preference_model.fit,
            merged_records,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return FeedbackTrainResponse(
        status="ready" if transition_preference_model.published else "pending",
        mode=mode,
        submitted_records=len(payload.records),
        records=len(merged_records),
        good_records=_good,
        bad_records=_bad,
        feature_dimension=transition_preference_model.dimension,
        dataset_records=len(merged_records),
        model_id=transition_preference_model.artifact_id or "",
        model_version=transition_preference_model.model_version,
        trained_at=transition_preference_model.trained_at or "",
        dataset_digest=transition_preference_model.dataset_hash or "",
        published=transition_preference_model.published,
        strategy_count=transition_preference_model.strategy_count,
        cv_roc_auc=transition_preference_model.cv_roc_auc,
        cv_f1_bad=transition_preference_model.cv_f1_bad,
        evaluation_folds=transition_preference_model.evaluation_folds,
    )


@app.get("/v1/feedback/status", response_model=FeedbackStatusResponse)
def transition_feedback_status() -> FeedbackStatusResponse:
    return FeedbackStatusResponse(
        status="ready" if transition_preference_model.published else "not_ready",
        mode=transition_preference_model.mode,  # type: ignore[arg-type]
        records=transition_preference_model.records,
        good_records=transition_preference_model.good_records,
        bad_records=transition_preference_model.bad_records,
        feature_dimension=transition_preference_model.dimension,
        model_id=transition_preference_model.artifact_id,
        model_version=transition_preference_model.model_version if transition_preference_model.ready else None,
        trained_at=transition_preference_model.trained_at,
        dataset_digest=transition_preference_model.dataset_hash,
        published=transition_preference_model.published,
        strategy_count=transition_preference_model.strategy_count,
        cv_roc_auc=transition_preference_model.cv_roc_auc,
        cv_f1_bad=transition_preference_model.cv_f1_bad,
        evaluation_folds=transition_preference_model.evaluation_folds,
    )


@app.post("/v1/feedback/predict", response_model=FeedbackPredictResponse)
def predict_transition_feedback(
    payload: FeedbackPredictRequest,
) -> FeedbackPredictResponse:
    if not transition_preference_model.published:
        return FeedbackPredictResponse(ready=False)
    try:
        good, bad = transition_preference_model.predict(payload.features, payload.decision)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return FeedbackPredictResponse(
        ready=True,
        good_probability=good,
        bad_probability=bad,
        innovation_score=transition_preference_model.predict_innovation(
            payload.features,
            payload.decision,
        ),
    )


@app.get("/v1/previews/{preview_id}", response_class=FileResponse)
def get_preview(preview_id: str) -> FileResponse:
    if not preview_id.isalnum():
        raise HTTPException(status_code=404, detail="Preview introuvable")
    path = settings.previews_dir / f"{preview_id}.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Preview introuvable")
    return FileResponse(path, media_type="audio/wav", filename=f"{preview_id}.wav")


@app.post("/v1/examples", response_model=ExampleResponse)
async def add_example(
    file: UploadFile = File(...),
    label: str = Form(...),
    role: str = Form("sound"),
    source: str | None = Form(None),
    notes: str | None = Form(None),
) -> ExampleResponse:
    if role not in {"sound", "transition", "segment"}:
        raise HTTPException(status_code=422, detail="role doit être sound, transition ou segment")
    if not label.strip():
        raise HTTPException(status_code=422, detail="label ne peut pas être vide")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=422, detail="fichier vide")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Fichier audio trop volumineux")
    return example_store.add(
        filename=file.filename or "audio.bin",
        content=content,
        label=label,
        role=role,
        source=source,
        notes=notes,
    )


@app.post("/v1/preferences/train", response_model=PreferenceTrainResponse)
async def train_preferences(payload: PreferenceTrainRequest) -> PreferenceTrainResponse:
    try:
        await run_in_threadpool(preference_model.fit, payload.examples)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PreferenceTrainResponse(
        status="ready",
        examples=len(payload.examples),
        embedding_dimension=preference_model.dimension,
    )


@app.post("/v1/preferences/predict", response_model=PreferencePredictResponse)
def predict_preferences(payload: PreferencePredictRequest) -> PreferencePredictResponse:
    try:
        good_probability, bad_probability = preference_model.predict(
            payload.left_embedding,
            payload.right_embedding,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return PreferencePredictResponse(
        good_probability=good_probability,
        bad_probability=bad_probability,
    )
