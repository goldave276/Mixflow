from __future__ import annotations

import json
import random
import tempfile
from uuid import uuid4
from pathlib import Path

from typing import Literal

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
    StemPolicyModel,
    evaluate_candidate,
    load_recent_signatures,
    record_duel,
    record_recent_signature,
    search_best_transition,
)
from .stem_mix import StemAction, action_signature, describe_stem_action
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
    use_stems: bool = Query(False),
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
        if use_stems and plan_payload is None:
            if stems_available():
                report, stem_fallback_reason = await run_in_threadpool(
                    _try_render_stem_preview,
                    temp_a,
                    temp_b,
                    output_path,
                    bars,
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


def _prune_old_previews(directory: Path, max_files: int = 40) -> None:
    wavs = sorted(directory.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in wavs[max_files:]:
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
) -> tuple[PreviewReport | None, str | None]:
    try:
        pair = prepare_pair(
            path_a,
            path_b,
            bars=min(bars, 16),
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
    recent = load_recent_signatures()
    best, ranked = search_best_transition(
        pair,
        stems_a,
        stems_b,
        _load_critic(),
        policy=policy,
        taste_model=taste,
        n_candidates=10,
        seed=random.randint(1, 2**31 - 1),
        originality=0.55,
        recent_signatures=recent,
    )
    record_recent_signature(action_signature(best.action))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, best.mix.T, LAB_SR, subtype="PCM_16")
    _prune_old_previews(output_path.parent)
    transition_sec = round(pair.trans_beats * pair.period_a, 3)
    outgoing_start = round(pair.a_start_sec + pair.lead_beats * pair.period_a, 3)
    plan = {
        "schema": "mixflow.transition-plan.v1",
        "from_deck": "A",
        "to_deck": "B",
        "strategy": "beatmatch_blend",
        "bars": min(bars, 16),
        "duration_sec": max(0.5, transition_sec),
        "outgoing_start_sec": max(0.0, outgoing_start),
        "incoming_start_sec": max(0.0, round(pair.b_start_sec, 3)),
        "target_playback_rate": round(float(pair.rate), 4),
        "echo_delay_sec": round(pair.period_a * 0.5, 4),
        "confidence": round(float(max(0.0, min(1.0, best.total_score))), 3),
        "vocal_collision_probability": round(float(max(0.0, min(1.0, best.plan.vocal_overlap))), 3),
        "reason": (
            f"IA unifiée (stems + Policy {policy.experience_count} exp. "
            f"+ Goût {taste.duel_count} duels) · {describe_stem_action(best.action)}"
        ),
        "actions": [],
    }
    return PreviewReport(
        output_path=str(output_path),
        bpm_a=round(60.0 / pair.period_a, 2),
        bpm_b=round(60.0 / (pair.period_a * pair.rate), 2),
        stretch_rate_b=round(pair.rate, 4),
        transition_sec=transition_sec,
        bars=min(bars, 16),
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
    pair = prepare_pair(path_a, path_b, bars=bars, allow_tempo_mismatch=True)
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
            recent = load_recent_signatures()
            best, ranked = search_best_transition(
                pair,
                stems_a,
                stems_b,
                critic,
                policy=policy,
                taste_model=taste,
                n_candidates=14,
                seed=random.randint(1, 2**31 - 1),
                originality=1.0,
                recent_signatures=recent,
            )

            def _style_bucket(cand: object) -> str:
                act = cand.action  # type: ignore[attr-defined]
                if act.quantized_loop_beats > 0:
                    return "loop"
                if act.filter_sweep > 0.45:
                    return "hpf_drop"
                if act.filter_sweep < -0.45:
                    return "lpf_open"
                if act.vocal_echo > 0.45:
                    return "echo_wash"
                if act.bass_swap_width <= 0.75:
                    return "bass_cut"
                return "smooth"

            sig_counts: dict[str, int] = {}
            for s in recent:
                sig_counts[s] = sig_counts.get(s, 0) + 1
            fresh_pool = [
                cand for cand in ranked if sig_counts.get(action_signature(cand.action), 0) < 2
            ]
            candidate_pool = fresh_pool if len(fresh_pool) >= 2 else ranked

            by_bucket: dict[str, object] = {}
            for cand in candidate_pool:
                bucket = _style_bucket(cand)
                if bucket not in by_bucket:
                    by_bucket[bucket] = cand

            if len(by_bucket) >= 2:
                bucket_list = list(by_bucket.values())
                first = random.choice(bucket_list[:2])
                remaining = [c for c in bucket_list[:4] if c is not first] or [
                    c for c in bucket_list if c is not first
                ]
                second = random.choice(remaining)
            else:
                first = candidate_pool[0]
                second = candidate_pool[min(len(candidate_pool) - 1, max(1, len(candidate_pool) // 2))]

            opt_a, opt_b = (second, first) if random.random() < 0.5 else (first, second)
            record_recent_signature(action_signature(opt_a.action))  # type: ignore[attr-defined]
            record_recent_signature(action_signature(opt_b.action))  # type: ignore[attr-defined]
            out_a.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_a, opt_a.mix.T, LAB_SR, subtype="PCM_16")  # type: ignore[attr-defined]
            sf.write(out_b, opt_b.mix.T, LAB_SR, subtype="PCM_16")  # type: ignore[attr-defined]
            _prune_old_previews(out_a.parent)
            mode = "stems"
            return DuelGenerateResponse(
                duel_id=duel_id,
                pair=f"{label_a} -> {label_b}",
                mode="stems",
                preview_a_url=f"/v1/previews/{id_a}",
                preview_b_url=f"/v1/previews/{id_b}",
                score_a=round(opt_a.total_score, 4),  # type: ignore[attr-defined]
                score_b=round(opt_b.total_score, 4),  # type: ignore[attr-defined]
                vocal_overlap_a=round(opt_a.plan.vocal_overlap, 4),  # type: ignore[attr-defined]
                vocal_overlap_b=round(opt_b.plan.vocal_overlap, 4),  # type: ignore[attr-defined]
                features_a=opt_a.outcome_features,  # type: ignore[attr-defined]
                features_b=opt_b.outcome_features,  # type: ignore[attr-defined]
                description_a=describe_stem_action(opt_a.action),  # type: ignore[attr-defined]
                description_b=describe_stem_action(opt_b.action),  # type: ignore[attr-defined]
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
        description_a="Mix stéréo (bass swap)",
        description_b="Mix stéréo (fondu)",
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
    bars: int = Query(8, ge=4, le=16),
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
