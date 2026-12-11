from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
from uuid import uuid4
from pathlib import Path

from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .audio import AudioDecodeError, analyze_audio_file
from .config import settings
from .critic import CriticProfile, TransitionCritic
from .dataset import ExampleStore, TransitionFeedbackStore
from .embedding import AudioEmbeddingModel
from .learning import PairPreferenceModel
from .online_library import (
    OnlineLibraryError,
    OnlineProvider,
    enabled_providers,
    fetch_online_audio,
    search_online_tracks,
)
from .renderer import PreviewReport, RenderError, render_preview
from .self_play import (
    BradleyTerryTasteModel,
    CandidateResult,
    StemPolicyModel,
    TransitionHistoryTracker,
    evaluate_candidate,
    extract_pair_features,
    record_duel,
    record_experience,
    search_best_transition,
    transition_signature,
)
from .stem_mix import StemAction
from .stem_policy_nn import extract_temporal_envelopes
from .stems import STEM_NAMES, StemUnavailable, separate_window, stems_available
from .transition_lab import LAB_SR, LabError, mix_baseline, prepare_pair
from .transition_learning import TransitionPreferenceModel
from .schemas import (
    AnalyzeResponse,
    DuelGenerateResponse,
    DuelStatusResponse,
    DuelVoteRequest,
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
    OnlineLibrarySearchResponse,
    OnlineTrackPayload,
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
stem_history_tracker = TransitionHistoryTracker(window=8, max_repeats=2)
RENDER_SEMAPHORE = asyncio.Semaphore(2)
PENDING_DUEL_EXPERIENCES: dict[str, tuple[list[float], object, CandidateResult, CandidateResult]] = {}
PENDING_DUEL_ALIASES: dict[str, str] = {}
PENDING_DUELS_PATH = Path(__file__).resolve().parent.parent / "data" / "models" / "pending_duels.json"


def _slice_or_separate_short_pair(
    pair: PairWindows,
    raw_a: dict[str, np.ndarray],
    raw_b: dict[str, np.ndarray],
    short_pair: PairWindows,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Réutilise les stems déjà séparés si la fenêtre courte est incluse dans la grande (évite un 2e Demucs)."""
    off_a = int(round((short_pair.a_start_sec - pair.a_start_sec) * pair.sr))
    off_b = int(round((short_pair.b_start_sec - pair.b_start_sec) * pair.sr))
    need_a = short_pair.a_raw.shape[1]
    need_b = short_pair.b_raw.shape[1]
    len_a = raw_a[STEM_NAMES[0]].shape[1]
    len_b = raw_b[STEM_NAMES[0]].shape[1]
    if 0 <= off_a and off_a + need_a <= len_a and 0 <= off_b and off_b + need_b <= len_b:
        return (
            {name: raw_a[name][:, off_a : off_a + need_a] for name in STEM_NAMES},
            {name: raw_b[name][:, off_b : off_b + need_b] for name in STEM_NAMES},
        )
    return separate_window(short_pair.a_raw, short_pair.sr), separate_window(short_pair.b_raw, short_pair.sr)


def _save_pending_duels_disk() -> None:
    try:
        PENDING_DUELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        serializable: dict[str, Any] = {}
        for key, (pf, env, cand_a, cand_b) in list(PENDING_DUEL_EXPERIENCES.items())[-32:]:
            serializable[key] = {
                "pf": pf,
                "env": np.round(np.asarray(env), 4).tolist() if env is not None else None,
                "a": {
                    "action": cand_a.action.to_full_vector().tolist(),
                    "score": cand_a.total_score,
                    "overlap": cand_a.plan.vocal_overlap,
                    "critic": cand_a.report.overall,
                },
                "b": {
                    "action": cand_b.action.to_full_vector().tolist(),
                    "score": cand_b.total_score,
                    "overlap": cand_b.plan.vocal_overlap,
                    "critic": cand_b.report.overall,
                },
            }
        PENDING_DUELS_PATH.write_text(
            json.dumps({"duels": serializable, "aliases": PENDING_DUEL_ALIASES}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def _pop_pending_duel(duel_id: str | None, pair_label: str) -> tuple[list[float], object, CandidateResult, CandidateResult] | None:
    key = duel_id or PENDING_DUEL_ALIASES.pop(pair_label, None)
    if key and key in PENDING_DUEL_EXPERIENCES:
        return PENDING_DUEL_EXPERIENCES.pop(key)
    if PENDING_DUELS_PATH.is_file():
        try:
            data = json.loads(PENDING_DUELS_PATH.read_text(encoding="utf-8"))
            aliases = data.get("aliases", {})
            lookup_key = key or aliases.get(pair_label)
            entry = data.get("duels", {}).pop(lookup_key, None) if lookup_key else None
            if entry is not None:
                from .critic import CriticReport
                from .stem_mix import StemAction, StemPlan
                PENDING_DUELS_PATH.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                def _rebuild(item: dict[str, Any]) -> CandidateResult:
                    return CandidateResult(
                        action=StemAction.from_vector(item["action"]),
                        plan=StemPlan({}, {}, 0.0, 0.0, float(item["overlap"]), 0.0),
                        report=CriticReport(float(item["critic"]), {}, {}, "disk"),
                        taste_score=0.5,
                        total_score=float(item["score"]),
                        outcome_features=[],
                        mix=np.zeros((2, 1), dtype=np.float32),
                    )
                env_arr = np.asarray(entry["env"], dtype=np.float32) if entry.get("env") is not None else None
                return entry["pf"], env_arr, _rebuild(entry["a"]), _rebuild(entry["b"])
        except (OSError, ValueError, KeyError):
            pass
    return None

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
    bars: int = Query(20, ge=2, le=64),
    max_stretch: float = Query(0.08, ge=0.0, le=0.2),
    preference_good_probability: float | None = Query(None, ge=0.0, le=1.0),
    use_stems: bool = Query(False),
    intent: str = Query("auto"),
    output_format: Literal["wav", "opus"] = Query("wav"),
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
        report: PreviewReport | None = None
        stem_fallback_reason: str | None = None
        async with RENDER_SEMAPHORE:
            if use_stems and plan_payload is None:
                if stems_available():
                    report, stem_fallback_reason = await run_in_threadpool(
                        _try_render_stem_preview,
                        temp_a,
                        temp_b,
                        output_path,
                        bars,
                        max_stretch,
                        intent,
                    )
                else:
                    stem_fallback_reason = "Environnement stems indisponible"
            if report is None:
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
        if output_format == "opus":
            opus_path = settings.previews_dir / f"{preview_id}.webm"
            encoded = await run_in_threadpool(_transcode_to_opus, output_path, opus_path)
            if encoded:
                output_path.unlink(missing_ok=True)
                output_path = opus_path
        _prune_old_previews(output_path.parent)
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
        output_path=str(output_path),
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
        bridge_start_a_sec=report.bridge_start_a_sec,
        bridge_resume_b_sec=report.bridge_resume_b_sec,
        bridge_duration_sec=report.bridge_duration_sec,
        stem_fallback_reason=stem_fallback_reason,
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
    opus_path = settings.previews_dir / f"{preview_id}.webm"
    if opus_path.is_file():
        return FileResponse(opus_path, media_type="audio/webm", filename=f"{preview_id}.webm")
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


def _transcode_to_opus(wav_path: Path, opus_path: Path) -> bool:
    """Encode un pont WAV en WebM/Opus (128 kbps) pour réduire la bande passante PWA."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not wav_path.is_file():
        return False
    completed = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "libopus",
            "-b:a",
            "128k",
            "-vbr",
            "on",
            "-f",
            "webm",
            str(opus_path),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not opus_path.is_file() or opus_path.stat().st_size == 0:
        opus_path.unlink(missing_ok=True)
        return False
    return True


def _prune_old_previews(directory: Path, max_files: int = 40) -> None:
    files = sorted(
        [*directory.glob("*.wav"), *directory.glob("*.webm")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in files[max_files:]:
        old.unlink(missing_ok=True)


def _load_critic() -> TransitionCritic:
    profile = settings.transition_model_path.with_name("critic_reference_profile.json")
    if profile.is_file():
        return TransitionCritic(CriticProfile.from_json(json.loads(profile.read_text(encoding="utf-8"))))
    return TransitionCritic()


def _try_render_stem_preview(
    path_a: Path,
    path_b: Path,
    output_path: Path,
    bars: int,
    max_stretch: float = 0.08,
    intent: str = "auto",
) -> tuple[PreviewReport | None, str | None]:
    del max_stretch
    try:
        pair = prepare_pair(
            path_a,
            path_b,
            bars=min(bars, 64),
            allow_tempo_mismatch=True,
        )
        raw_a = separate_window(pair.a_raw, pair.sr)
        raw_b = separate_window(pair.b_raw, pair.sr)
    except (LabError, StemUnavailable, OSError, ValueError) as error:
        return None, str(error)
    stems_a = {}
    stems_b = {}
    for name in STEM_NAMES:
        stems_a[name], stems_b[name] = pair.place(raw_a[name], pair.stretch_b(raw_b[name]))
    policy = StemPolicyModel.load()
    taste = BradleyTerryTasteModel.load()
    critic = _load_critic()
    best, ranked = search_best_transition(
        pair,
        stems_a,
        stems_b,
        critic,
        policy=policy,
        taste_model=taste,
        n_candidates=6,
        originality=0.35,
        recent_signatures=stem_history_tracker.recent(),
        max_repeats=2,
        intent=intent,
    )
    # Garde-fou rythmique : si la fenêtre longue dérive (rhythm < 0.45), bascule automatiquement en 8 mesures propres.
    if pair.trans_beats >= 48 and pair.tempo_matched and best.report.scores["rhythm"] < 0.45:
        try:
            short_pair = prepare_pair(
                path_a,
                path_b,
                bars=8,
                allow_tempo_mismatch=True,
            )
            short_raw_a, short_raw_b = _slice_or_separate_short_pair(pair, raw_a, raw_b, short_pair)
            short_stems_a = {}
            short_stems_b = {}
            for name in STEM_NAMES:
                short_stems_a[name], short_stems_b[name] = short_pair.place(
                    short_raw_a[name], short_pair.stretch_b(short_raw_b[name])
                )
            short_best, short_ranked = search_best_transition(
                short_pair,
                short_stems_a,
                short_stems_b,
                critic,
                policy=policy,
                taste_model=taste,
                n_candidates=6,
                originality=0.35,
                recent_signatures=stem_history_tracker.recent(),
                max_repeats=2,
                intent=intent,
            )
            if short_best.report.scores["rhythm"] > best.report.scores["rhythm"] + 0.10:
                pair = short_pair
                best = short_best
                ranked = short_ranked
        except (LabError, StemUnavailable, OSError, ValueError):
            pass
    clean = [
        cand for cand in ranked
        if (not pair.tempo_matched or cand.report.scores["rhythm"] >= 0.65)
        and cand.report.scores["bass"] >= 0.65
        and cand.report.scores["loudness"] >= 0.65
        and cand.plan.vocal_overlap <= 0.02
    ]
    if clean:
        best = clean[0]
    stem_history_tracker.record(transition_signature(pair, best.action))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, best.mix.T, LAB_SR, subtype="PCM_16")
    _prune_old_previews(output_path.parent)
    transition_sec = round(pair.trans_beats * pair.period_a, 3)
    outgoing_start = round(pair.a_start_sec + pair.lead_beats * pair.period_a, 3)
    actual_bars = max(2, pair.trans_beats // 4)
    plan = {
        "schema": "mixflow.transition-plan.v1",
        "from_deck": "A",
        "to_deck": "B",
        "strategy": "beatmatch_blend" if pair.tempo_matched else "echo_out",
        "bars": actual_bars,
        "duration_sec": max(0.5, transition_sec),
        "outgoing_start_sec": max(0.0, outgoing_start),
        "incoming_start_sec": max(0.0, round(pair.b_start_sec, 3)),
        "target_playback_rate": round(float(pair.rate), 4),
        "echo_delay_sec": round(pair.period_a * 0.5, 4),
        "confidence": round(float(max(0.0, min(1.0, best.total_score))), 3),
        "vocal_collision_probability": round(float(max(0.0, min(1.0, best.plan.vocal_overlap))), 3),
        "reason": (
            f"IA unifiée (stems + Policy {policy.experience_count} exp. "
            f"+ Goût {taste.duel_count} duels)"
        ),
        "actions": [],
    }
    return PreviewReport(
        output_path=str(output_path),
        bpm_a=round(60.0 / pair.period_a, 2),
        bpm_b=round(60.0 / (pair.period_a * pair.rate), 2),
        stretch_rate_b=round(pair.rate, 4),
        transition_sec=transition_sec,
        bars=actual_bars,
        start_a_sec=round(pair.a_start_sec, 3),
        start_b_sec=round(pair.b_start_sec, 3),
        candidates_evaluated=len(ranked),
        selected_profile=(
            f"stems_unified (crit={best.report.overall:.2f}, "
            f"taste={best.taste_score:.2f}, pol={policy.experience_count})"
        ),
        transition_plan=plan,
        bridge_start_a_sec=round(pair.a_start_sec, 4),
        bridge_resume_b_sec=round(
            pair.b_start_sec + (pair.trans_beats + pair.tail_beats) * pair.period_a * pair.rate,
            4,
        ),
        bridge_duration_sec=round(pair.total_n / pair.sr, 4),
    ), None


def _choose_brain_duel_bars(duel_id: str, pair: PairWindows) -> int:
    """Choisit la durée libre (4 à 24 mesures) selon l'écart réel de BPM détecté sur la paire."""
    if not pair.tempo_matched:
        # Minimum 4 mesures (16 temps) pour laisser l'air de calibrer proprement sans précipitation.
        return 4
    if abs(pair.rate - 1.0) > 0.04:
        choices = (8, 12)
    else:
        choices = (8, 12, 16, 20, 24)
    idx = int(duel_id[:4], 16) % len(choices)
    return choices[idx]


def _generate_duel_sync(
    path_a: Path,
    path_b: Path,
    label_a: str,
    label_b: str,
    bars: int,
    out_a: Path,
    out_b: Path,
    id_a: str,
    id_b: str,
    duel_id: str,
) -> DuelGenerateResponse:
    probe_bars = 16 if bars <= 0 else bars
    pair = prepare_pair(path_a, path_b, bars=probe_bars, allow_tempo_mismatch=True)
    if bars <= 0:
        brain_bars = _choose_brain_duel_bars(duel_id, pair)
        if brain_bars != probe_bars:
            pair = prepare_pair(path_a, path_b, bars=brain_bars, allow_tempo_mismatch=True)
    critic = _load_critic()
    taste = BradleyTerryTasteModel.load()
    policy = StemPolicyModel.load()
    mode: str = "stereo"

    if stems_available():
        try:
            raw_a = separate_window(pair.a_raw, pair.sr)
            raw_b = separate_window(pair.b_raw, pair.sr)
            stems_a = {}
            stems_b = {}
            for name in STEM_NAMES:
                stems_a[name], stems_b[name] = pair.place(raw_a[name], pair.stretch_b(raw_b[name]))
            best, ranked = search_best_transition(
                pair,
                stems_a,
                stems_b,
                critic,
                policy=policy,
                taste_model=taste,
                n_candidates=8,
                originality=0.55,
                recent_signatures=stem_history_tracker.recent(),
                max_repeats=2,
            )
            if bars <= 0 and pair.trans_beats >= 48 and pair.tempo_matched and best.report.scores["rhythm"] < 0.45:
                short_pair = prepare_pair(path_a, path_b, bars=8, allow_tempo_mismatch=True)
                short_raw_a, short_raw_b = _slice_or_separate_short_pair(pair, raw_a, raw_b, short_pair)
                short_sa, short_sb = {}, {}
                for name in STEM_NAMES:
                    short_sa[name], short_sb[name] = short_pair.place(
                        short_raw_a[name], short_pair.stretch_b(short_raw_b[name])
                    )
                short_best, short_ranked = search_best_transition(
                    short_pair,
                    short_sa,
                    short_sb,
                    critic,
                    policy=policy,
                    taste_model=taste,
                    n_candidates=8,
                    originality=0.55,
                    recent_signatures=stem_history_tracker.recent(),
                    max_repeats=2,
                )
                if short_best.report.scores["rhythm"] > best.report.scores["rhythm"] + 0.10:
                    pair, stems_a, stems_b, best, ranked = short_pair, short_sa, short_sb, short_best, short_ranked
            best_sig = transition_signature(pair, best.action)
            stem_history_tracker.record(best_sig)
            challenger = next(
                (
                    item
                    for item in ranked[1:]
                    if item.report.scores["rhythm"] >= 0.50
                    and transition_signature(pair, item.action) != best_sig
                ),
                next(
                    (item for item in ranked[1:] if item.report.scores["rhythm"] >= 0.50),
                    ranked[1] if len(ranked) > 1 else ranked[0],
                ),
            )
            stem_history_tracker.record(transition_signature(pair, challenger.action))
            pair_label = f"{label_a} -> {label_b}"
            pf = extract_pair_features(pair, stems_a, stems_b)
            env = extract_temporal_envelopes(stems_a, stems_b, pair.lead_n, pair.lead_n + pair.trans_n)
            if len(PENDING_DUEL_EXPERIENCES) >= 32:
                PENDING_DUEL_EXPERIENCES.pop(next(iter(PENDING_DUEL_EXPERIENCES)))
            PENDING_DUEL_EXPERIENCES[duel_id] = (pf, env, best, challenger)
            PENDING_DUEL_ALIASES[pair_label] = duel_id
            _save_pending_duels_disk()
            out_a.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_a, best.mix.T, LAB_SR, subtype="PCM_16")
            sf.write(out_b, challenger.mix.T, LAB_SR, subtype="PCM_16")
            _prune_old_previews(out_a.parent)
            mode = "stems"
            return DuelGenerateResponse(
                duel_id=duel_id,
                pair=f"{label_a} -> {label_b}",
                mode="stems",
                preview_a_url=f"/v1/previews/{id_a}",
                preview_b_url=f"/v1/previews/{id_b}",
                score_a=round(best.total_score, 4),
                score_b=round(challenger.total_score, 4),
                vocal_overlap_a=round(best.plan.vocal_overlap, 4),
                vocal_overlap_b=round(challenger.plan.vocal_overlap, 4),
                features_a=best.outcome_features,
                features_b=challenger.outcome_features,
            )
        except StemUnavailable:
            pass

    # Fallback stéréo si Demucs n'est pas installé.
    mix_a = mix_baseline(pair, bass_swap=True)
    mix_b = mix_baseline(pair, bass_swap=False)
    rep_a = critic.score(mix_a, LAB_SR)
    rep_b = critic.score(mix_b, LAB_SR)
    act = StemAction()
    feat_a = [0.0, rep_a.scores["rhythm"], rep_a.scores["bass"], rep_a.scores["loudness"], rep_a.scores["headroom"], rep_a.scores["stereo"], *[round(float(v), 5) for v in act.to_vector()]]
    feat_b = [0.0, rep_b.scores["rhythm"], rep_b.scores["bass"], rep_b.scores["loudness"], rep_b.scores["headroom"], rep_b.scores["stereo"], *[round(float(v), 5) for v in act.to_vector()]]
    out_a.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_a, mix_a.T, LAB_SR, subtype="PCM_16")
    sf.write(out_b, mix_b.T, LAB_SR, subtype="PCM_16")
    _prune_old_previews(out_a.parent)
    return DuelGenerateResponse(
        duel_id=duel_id,
        pair=f"{label_a} -> {label_b}",
        mode=mode,  # type: ignore[arg-type]
        preview_a_url=f"/v1/previews/{id_a}",
        preview_b_url=f"/v1/previews/{id_b}",
        score_a=round(rep_a.overall, 4),
        score_b=round(rep_b.overall, 4),
        vocal_overlap_a=0.0,
        vocal_overlap_b=0.0,
        features_a=feat_a,
        features_b=feat_b,
    )


def _current_duel_status() -> DuelStatusResponse:
    taste = BradleyTerryTasteModel.load()
    policy = StemPolicyModel.load()
    return DuelStatusResponse(
        taste_ready=taste.ready,
        duel_count=taste.duel_count,
        policy_ready=policy.ready,
        experience_count=policy.experience_count,
        stems_available=stems_available(),
    )


@app.get("/v1/duels/status", response_model=DuelStatusResponse)
def duel_status() -> DuelStatusResponse:
    return _current_duel_status()


@app.post("/v1/duels/generate", response_model=DuelGenerateResponse)
async def generate_duel_endpoint(
    track_a: UploadFile = File(...),
    track_b: UploadFile = File(...),
    bars: int = Query(0, ge=0, le=64),
) -> DuelGenerateResponse:
    temp_a: Path | None = None
    temp_b: Path | None = None
    duel_id = uuid4().hex[:12]
    id_a = uuid4().hex
    id_b = uuid4().hex
    out_a = settings.previews_dir / f"{id_a}.wav"
    out_b = settings.previews_dir / f"{id_b}.wav"
    try:
        temp_a = await _save_upload_to_temp(track_a)
        temp_b = await _save_upload_to_temp(track_b)
        return await run_in_threadpool(
            _generate_duel_sync,
            temp_a,
            temp_b,
            Path(track_a.filename or "track_a").stem,
            Path(track_b.filename or "track_b").stem,
            bars,
            out_a,
            out_b,
            id_a,
            id_b,
            duel_id,
        )
    except (AudioDecodeError, LabError, OSError, RenderError, ValueError) as error:
        out_a.unlink(missing_ok=True)
        out_b.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        if temp_a is not None:
            temp_a.unlink(missing_ok=True)
        if temp_b is not None:
            temp_b.unlink(missing_ok=True)


@app.post("/v1/duels/vote", response_model=DuelStatusResponse)
def vote_duel_endpoint(payload: DuelVoteRequest) -> DuelStatusResponse:
    record_duel(payload.pair, payload.features_a, payload.features_b, payload.winner)
    pending = _pop_pending_duel(payload.duel_id, payload.pair)
    if pending is not None and payload.winner in ("a", "b"):
        pf, env, cand_a, cand_b = pending
        chosen = cand_a if payload.winner == "a" else cand_b
        record_experience(
            payload.pair,
            pf,
            chosen,
            temporal_envelopes=env,  # type: ignore[arg-type]
        )
    return _current_duel_status()


@app.get("/v1/library/search", response_model=OnlineLibrarySearchResponse)
async def search_online_library_endpoint(
    q: str = Query(..., min_length=1, max_length=120),
    provider: Literal["all", "audius", "jamendo", "freesound"] = Query("all"),
    limit: int = Query(12, ge=1, le=30),
) -> OnlineLibrarySearchResponse:
    try:
        tracks = await run_in_threadpool(search_online_tracks, q, provider, limit)
    except OnlineLibraryError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return OnlineLibrarySearchResponse(
        query=q.strip(),
        providers_enabled=enabled_providers(),
        items=[
            OnlineTrackPayload(
                provider=item.provider,
                track_id=item.track_id,
                title=item.title,
                artist=item.artist,
                duration_sec=item.duration_sec,
                genre=item.genre,
                bpm=item.bpm,
                license=item.license,
                stream_url=item.stream_url,
                artwork_url=item.artwork_url,
                source_url=item.source_url,
                mime_type=item.mime_type,
            )
            for item in tracks
        ],
    )


@app.get("/v1/library/stream/{provider}/{track_id}")
async def stream_online_library_endpoint(
    provider: OnlineProvider,
    track_id: str,
) -> Response:
    provenance_log = settings.examples_dir / "online_sources.jsonl"
    try:
        audio_bytes, mime_type, license_label = await run_in_threadpool(
            fetch_online_audio,
            provider,
            track_id,
            settings.max_upload_bytes,
            provenance_log,
        )
    except OnlineLibraryError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return Response(
        content=audio_bytes,
        media_type=mime_type,
        headers={
            "X-MixFlow-License": license_label,
            "X-MixFlow-Source": f"{provider}:{track_id}",
        },
    )
