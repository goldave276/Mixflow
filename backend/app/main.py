from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from .audio import AudioDecodeError, analyze_audio_file
from .config import settings
from .dataset import ExampleStore
from .embedding import AudioEmbeddingModel
from .learning import PairPreferenceModel
from .schemas import (
    AnalyzeResponse,
    ExampleResponse,
    HealthResponse,
    PreferencePredictRequest,
    PreferencePredictResponse,
    PreferenceTrainRequest,
    PreferenceTrainResponse,
)


app = FastAPI(
    title="MixFlow Audio Intelligence",
    version="0.1.0",
    description=(
        "Waveform understanding and learned audio representations. "
        "Transition decisions are intentionally not implemented here."
    ),
)
embedding_model = AudioEmbeddingModel(
    settings.model_id,
    local_files_only=settings.model_local_only,
)
example_store = ExampleStore(settings.examples_dir)
preference_model = PairPreferenceModel()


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
