"""Pilier 3 : Boucle d'auto-entraînement (Expert Iteration) + Duels A/B (Bradley-Terry).

Trois briques séparées et légères :
1. `BradleyTerryTasteModel` : apprend le goût du DJ à partir de duels A vs B
   (beaucoup plus rapide et fiable que des notes isolées).
2. `StemPolicyModel` : prédit les paramètres `StemAction` directement à partir
   des caractéristiques audio de la paire `(A, B)`.
3. `search_best_transition` : explore des variantes autour de la Policy, les fait
   écouter par l'Oreille interne (`TransitionCritic` + anti-collision vocale +
   modèle de goût), et garde la meilleure pour enrichir le dataset d'entraînement.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .config import settings
from .critic import CriticReport, TransitionCritic
from .stem_mix import StemAction, StemPlan, action_signature, build_stem_plan, mix_stems
from .transition_lab import LAB_SR, PairWindows

MIN_DUELS_FOR_TASTE = 3
MIN_EXPERIENCES_FOR_POLICY = 4
RECENT_HISTORY_WINDOW = 24

DUELS_PATH = settings.transition_model_path.with_name("transition_duels.jsonl")
TASTE_MODEL_PATH = settings.transition_model_path.with_name("taste_model.json")
EXPERIENCES_PATH = settings.transition_model_path.with_name("self_play_experiences.jsonl")
POLICY_MODEL_PATH = settings.transition_model_path.with_name("stem_policy.json")
RECENT_SIGNATURES_PATH = settings.transition_model_path.with_name("recent_transition_signatures.json")


def load_recent_signatures(path: Path = RECENT_SIGNATURES_PATH) -> list[str]:
    """Charge l'historique glissant des dernières signatures de transitions."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if isinstance(item, str)][-RECENT_HISTORY_WINDOW:]


def record_recent_signature(signature: str, path: Path = RECENT_SIGNATURES_PATH) -> list[str]:
    """Ajoute une signature à l'historique glissant (max `RECENT_HISTORY_WINDOW`)."""
    history = [*load_recent_signatures(path), signature][-RECENT_HISTORY_WINDOW:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return history


def _stem_rms(stem: np.ndarray, start: int, end: int) -> float:
    segment = stem[:, max(0, start) : min(stem.shape[1], end)]
    if segment.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(segment.astype(np.float64) ** 2)))


def _active_ratio(stem: np.ndarray, start: int, end: int, threshold: float = 0.02) -> float:
    segment = np.mean(stem[:, max(0, start) : min(stem.shape[1], end)], axis=0)
    if segment.size < 100:
        return 0.0
    hop = max(1, segment.size // 20)
    frames = segment.size // hop
    rms = np.sqrt(np.mean(segment[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    return float(np.mean(rms > threshold))


def _harmonic_compatibility(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> float:
    """Similarité cosinus (0..1) des profils harmoniques (chroma) de `other` sur la transition."""
    start = max(0, pair.lead_n)
    end = min(stems_a["other"].shape[1], stems_b["other"].shape[1], pair.lead_n + pair.trans_n)
    if end - start < 2048:
        return 0.5
    seg_a = np.mean(stems_a["other"][:, start:end], axis=0).astype(np.float32)
    seg_b = np.mean(stems_b["other"][:, start:end], axis=0).astype(np.float32)
    rms_a = float(np.sqrt(np.mean(seg_a.astype(np.float64) ** 2)))
    rms_b = float(np.sqrt(np.mean(seg_b.astype(np.float64) ** 2)))
    if rms_a < 1e-4 or rms_b < 1e-4:
        return 0.5
    chroma_a = np.mean(librosa.feature.chroma_stft(y=seg_a, sr=pair.sr), axis=1)
    chroma_b = np.mean(librosa.feature.chroma_stft(y=seg_b, sr=pair.sr), axis=1)
    norm_a = float(np.linalg.norm(chroma_a))
    norm_b = float(np.linalg.norm(chroma_b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.5
    return float(np.clip(np.dot(chroma_a, chroma_b) / (norm_a * norm_b), 0.0, 1.0))


def extract_pair_features(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> list[float]:
    """11 descripteurs scalaires de la paire (A, B) sur la fenêtre de transition."""
    start = pair.lead_n
    end = pair.lead_n + pair.trans_n
    bpm_a = 60.0 / max(pair.period_a, 1e-3)
    return [
        round(bpm_a / 120.0, 5),
        round(pair.rate - 1.0, 5),
        round(_active_ratio(stems_a["vocals"], start, end), 5),
        round(_active_ratio(stems_b["vocals"], start, end), 5),
        round(_stem_rms(stems_a["bass"], start, end), 5),
        round(_stem_rms(stems_b["bass"], start, end), 5),
        round(_stem_rms(stems_a["drums"], start, end), 5),
        round(_stem_rms(stems_b["drums"], start, end), 5),
        round(_stem_rms(stems_a["other"], start, end), 5),
        round(_stem_rms(stems_b["other"], start, end), 5),
        round(_harmonic_compatibility(pair, stems_a, stems_b), 5),
    ]


def _pad_vector(values: list[float], target_len: int, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size >= target_len:
        return arr[:target_len]
    return np.concatenate([arr, np.full(target_len - arr.size, fill, dtype=np.float64)])


def extract_outcome_features(
    plan: StemPlan,
    report: CriticReport,
    action: StemAction,
) -> list[float]:
    """17 descripteurs scalaires d'une transition rendue (pour le modèle de goût)."""
    return [
        round(float(plan.vocal_overlap), 5),
        round(float(report.scores["rhythm"]), 5),
        round(float(report.scores["bass"]), 5),
        round(float(report.scores["loudness"]), 5),
        round(float(report.scores["headroom"]), 5),
        round(float(report.scores["stereo"]), 5),
        *[round(float(v), 5) for v in action.to_vector()],
    ]


@dataclass(frozen=True)
class CandidateResult:
    action: StemAction
    plan: StemPlan
    report: CriticReport
    taste_score: float
    total_score: float
    outcome_features: list[float]
    mix: np.ndarray


def evaluate_candidate(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
    critic: TransitionCritic,
    taste_model: "BradleyTerryTasteModel | None" = None,
    *,
    harmonic_compat: float | None = None,
) -> CandidateResult:
    """Rend une action sur les stems et la note via l'Oreille interne + modèle de goût."""
    clamped = action.clamped()
    plan = build_stem_plan(pair, stems_a, stems_b, clamped)
    mix = mix_stems(stems_a, stems_b, plan)
    report = critic.score(mix, pair.sr)
    outcome = extract_outcome_features(plan, report, clamped)
    taste = taste_model.score(outcome) if taste_model is not None else 0.5
    harm = _harmonic_compatibility(pair, stems_a, stems_b) if harmonic_compat is None else float(harmonic_compat)

    vocal_score = float(np.clip(1.0 - plan.vocal_overlap * 5.0, 0.0, 1.0))
    # Pénalité dure en cas de clipping ou de trou de volume manifeste.
    safety_penalty = 0.0
    if report.scores["headroom"] < 0.7:
        safety_penalty += 0.35
    if report.scores["loudness"] < 0.3:
        safety_penalty += 0.25

    clash_penalty = 0.0
    if harm < 0.65 and clamped.other_overlap > 0.35:
        filter_relief = 0.5 if abs(clamped.filter_sweep) >= 0.45 else 1.0
        clash_penalty = (0.65 - harm) * (clamped.other_overlap - 0.35) * 0.25 * filter_relief

    if taste_model is not None and taste_model.ready:
        total = 0.40 * report.overall + 0.30 * vocal_score + 0.30 * taste - safety_penalty - clash_penalty
    else:
        total = 0.45 * report.overall + 0.35 * vocal_score + 0.20 * taste - safety_penalty - clash_penalty
    return CandidateResult(
        action=clamped,
        plan=plan,
        report=report,
        taste_score=float(taste),
        total_score=float(total),
        outcome_features=outcome,
        mix=mix,
    )


class BradleyTerryTasteModel:
    """Modèle de goût appris par comparaisons par paires (A vs B)."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None
        self.duel_count: int = 0

    @property
    def ready(self) -> bool:
        return self.coef is not None and self.duel_count >= MIN_DUELS_FOR_TASTE

    def fit(self, duels: list[dict[str, Any]]) -> bool:
        usable = [d for d in duels if d.get("winner") in ("a", "b")]
        self.duel_count = len(usable)
        if len(usable) < MIN_DUELS_FOR_TASTE:
            self.coef = None
            return False

        target_dim = max(
            max((len(d["features_a"]) for d in usable), default=17),
            max((len(d["features_b"]) for d in usable), default=17),
        )
        all_fa = [_pad_vector(d["features_a"], target_dim) for d in usable]
        all_fb = [_pad_vector(d["features_b"], target_dim) for d in usable]
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaler.fit(np.vstack(all_fa + all_fb))
        scale = np.maximum(scaler.scale_, 0.05)

        x_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        for duel, fa, fb in zip(usable, all_fa, all_fb):
            za = (fa - scaler.mean_) / scale
            zb = (fb - scaler.mean_) / scale
            diff = (za - zb) if duel["winner"] == "a" else (zb - za)
            x_rows.append(diff)
            y_rows.append(1)
            x_rows.append(-diff)
            y_rows.append(0)

        x = np.vstack(x_rows)
        y = np.asarray(y_rows, dtype=np.int64)
        clf = LogisticRegression(C=0.5, max_iter=500, fit_intercept=False)
        clf.fit(x, y)
        self.mean = scaler.mean_
        self.scale = scale
        self.coef = clf.coef_[0]
        return True

    def score(self, outcome_features: list[float]) -> float:
        if not self.ready or self.coef is None or self.mean is None or self.scale is None:
            return 0.5
        vec = _pad_vector(outcome_features, self.coef.size)
        x = (vec - self.mean) / self.scale
        logit = float(np.clip(np.dot(self.coef, x), -12.0, 12.0))
        return float(1.0 / (1.0 + np.exp(-logit)))

    def save(self, path: Path = TASTE_MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mixflow.taste-bt.v1",
            "duel_count": self.duel_count,
            "ready": self.ready,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
            "coef": self.coef.tolist() if self.coef is not None else None,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = TASTE_MODEL_PATH) -> "BradleyTerryTasteModel":
        model = cls()
        if not path.is_file():
            return model
        data = json.loads(path.read_text(encoding="utf-8"))
        model.duel_count = int(data.get("duel_count", 0))
        if data.get("coef") is not None:
            model.mean = np.asarray(data["mean"], dtype=np.float64)
            model.scale = np.asarray(data["scale"], dtype=np.float64)
            model.coef = np.asarray(data["coef"], dtype=np.float64)
        return model


class StemPolicyModel:
    """Policy légère prédisant `StemAction` depuis les descripteurs de la paire (A, B)."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None  # shape (8, 10)
        self.intercept: np.ndarray | None = None  # shape (8,)
        self.experience_count: int = 0

    @property
    def ready(self) -> bool:
        return self.coef is not None and self.experience_count >= MIN_EXPERIENCES_FOR_POLICY

    def fit(self, experiences: list[dict[str, Any]]) -> bool:
        self.experience_count = len(experiences)
        if len(experiences) < MIN_EXPERIENCES_FOR_POLICY:
            self.coef = None
            return False
        x = np.vstack([_pad_vector(e["pair_features"], 11, fill=0.5) for e in experiences])
        y = np.vstack([_pad_vector(e["action"], 11) for e in experiences])
        weights = np.asarray([max(0.1, float(e.get("score", 0.5))) for e in experiences], dtype=np.float64)

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        reg_core = Ridge(alpha=2.0)
        reg_core.fit(x_scaled, y[:, :8], sample_weight=weights)

        # Entraîne les 3 têtes FX (filtre, écho, boucle) uniquement sur les expériences 11D
        # afin d'éviter la dilution vers 0 par les anciennes expériences 8D.
        mask_11d = np.asarray([len(e.get("action", [])) >= 11 for e in experiences], dtype=bool)
        if int(np.sum(mask_11d)) >= MIN_EXPERIENCES_FOR_POLICY:
            reg_fx = Ridge(alpha=2.0)
            reg_fx.fit(x_scaled[mask_11d], y[mask_11d, 8:11], sample_weight=weights[mask_11d])
            fx_coef = reg_fx.coef_
            fx_intercept = reg_fx.intercept_
        else:
            fx_coef = np.zeros((3, x_scaled.shape[1]), dtype=np.float64)
            fx_intercept = np.zeros(3, dtype=np.float64)

        self.mean = scaler.mean_
        self.scale = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0)
        self.coef = np.vstack([reg_core.coef_, fx_coef])
        self.intercept = np.concatenate([reg_core.intercept_, fx_intercept])
        return True

    def predict(self, pair_features: list[float]) -> StemAction:
        if not self.ready or self.coef is None or self.intercept is None or self.mean is None or self.scale is None:
            return StemAction()
        vec = _pad_vector(pair_features, self.mean.size, fill=0.5)
        x = (vec - self.mean) / self.scale
        raw = self.coef @ x + self.intercept
        return StemAction.from_vector(raw)

    def save(self, path: Path = POLICY_MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mixflow.stem-policy.v1",
            "experience_count": self.experience_count,
            "ready": self.ready,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
            "coef": self.coef.tolist() if self.coef is not None else None,
            "intercept": self.intercept.tolist() if self.intercept is not None else None,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = POLICY_MODEL_PATH) -> "StemPolicyModel":
        model = cls()
        if not path.is_file():
            return model
        data = json.loads(path.read_text(encoding="utf-8"))
        model.experience_count = int(data.get("experience_count", 0))
        if data.get("coef") is not None:
            model.mean = np.asarray(data["mean"], dtype=np.float64)
            model.scale = np.asarray(data["scale"], dtype=np.float64)
            model.coef = np.asarray(data["coef"], dtype=np.float64)
            model.intercept = np.asarray(data["intercept"], dtype=np.float64)
        return model


def search_best_transition(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    critic: TransitionCritic,
    *,
    policy: StemPolicyModel | None = None,
    taste_model: BradleyTerryTasteModel | None = None,
    n_candidates: int = 16,
    seed: int = 42,
    originality: float = 0.0,
    recent_signatures: list[str] | None = None,
) -> tuple[CandidateResult, list[CandidateResult]]:
    """Explore des variations autour de la Policy, bannit toute recette déjà vue 2 fois et garde le meilleur résultat."""
    pair_features = extract_pair_features(pair, stems_a, stems_b)
    center = policy.predict(pair_features) if policy is not None else StemAction()
    center_vec = center.to_vector()
    noise_scales = np.asarray(
        [0.15, 1.5, 0.15, 1.2, 0.25, 0.25, 0.25, 1.2, 0.45, 0.35, 1.5],
        dtype=np.float64,
    )
    explore_mult = 1.0 + max(0.0, float(originality)) * 0.6
    low_bounds = np.asarray([0.25, 1.0, 0.25, 0.25, 0.25, 0.125, 0.0, 1.0, -1.0, 0.0, 0.0], dtype=np.float64)
    high_bounds = np.asarray([0.75, 8.0, 0.75, 6.0, 1.0, 1.0, 0.875, 6.0, 1.0, 1.0, 8.0], dtype=np.float64)

    counts: dict[str, int] = {}
    if recent_signatures:
        for sig in recent_signatures:
            counts[sig] = counts.get(sig, 0) + 1
    last_sig = recent_signatures[-1] if recent_signatures else None

    rng = np.random.default_rng(seed)
    actions: list[StemAction] = [center]
    if originality >= 0.25 and n_candidates >= 4:
        loop_choice = float(rng.choice([2.0, 4.0, 8.0]))
        actions.extend(
            [
                # Club HPF Drop + Echo Wash (varié à chaque tirage)
                StemAction(
                    drums_swap_pos=0.5 + float(rng.uniform(-0.08, 0.08)),
                    drums_swap_width=1.0,
                    bass_swap_pos=0.5 + float(rng.uniform(-0.08, 0.08)),
                    bass_swap_width=0.25,
                    other_overlap=0.45,
                    a_vocal_out_pos=0.5,
                    b_vocal_in_pos=0.5,
                    vocal_ramp_beats=1.5,
                    filter_sweep=0.85 + float(rng.uniform(-0.12, 0.12)),
                    vocal_echo=0.70 + float(rng.uniform(-0.12, 0.12)),
                    loop_out_beats=0.0,
                ).clamped(),
                # LPF Opening + Crisp Bass Swap (varié à chaque tirage)
                StemAction(
                    drums_swap_pos=0.5 + float(rng.uniform(-0.08, 0.08)),
                    drums_swap_width=2.0,
                    bass_swap_pos=0.5 + float(rng.uniform(-0.08, 0.08)),
                    bass_swap_width=0.5,
                    other_overlap=0.75,
                    a_vocal_out_pos=0.5,
                    b_vocal_in_pos=0.375,
                    vocal_ramp_beats=2.0,
                    filter_sweep=-0.80 + float(rng.uniform(-0.12, 0.12)),
                    vocal_echo=0.35 + float(rng.uniform(-0.12, 0.12)),
                    loop_out_beats=0.0,
                ).clamped(),
                # Tension Loop + HPF Cut (boucle 2/4/8t variée à chaque tirage)
                StemAction(
                    drums_swap_pos=0.625 + float(rng.uniform(-0.08, 0.08)),
                    drums_swap_width=1.0,
                    bass_swap_pos=0.625 + float(rng.uniform(-0.08, 0.08)),
                    bass_swap_width=0.25,
                    other_overlap=0.40,
                    a_vocal_out_pos=0.5,
                    b_vocal_in_pos=0.625,
                    vocal_ramp_beats=1.5,
                    filter_sweep=0.88 + float(rng.uniform(-0.12, 0.12)),
                    vocal_echo=0.60 + float(rng.uniform(-0.12, 0.12)),
                    loop_out_beats=loop_choice,
                ).clamped(),
            ]
        )
    idx = 0
    while len(actions) < max(1, n_candidates):
        force_novel_uniform = (recent_signatures is not None and idx % 2 == 0) or (
            originality > 0.0 and idx % 3 == 2
        )
        if force_novel_uniform:
            # Exploration créative sur tout l'espace valide en évitant les signatures déjà vues >= 2 fois.
            chosen_act = StemAction.from_vector(rng.uniform(low_bounds, high_bounds))
            for _ in range(12):
                cand_act = StemAction.from_vector(rng.uniform(low_bounds, high_bounds))
                chosen_act = cand_act
                if counts.get(action_signature(cand_act), 0) < 2:
                    break
            actions.append(chosen_act)
        else:
            if idx % 5 == 4:
                # Redémarrage diversifié pour éviter de s'enfermer dans un optimum local.
                base = StemAction().to_vector()
                scale = noise_scales * 1.4 * explore_mult
            else:
                base = center_vec
                scale = noise_scales * explore_mult
            sample = base + rng.normal(0.0, scale)
            actions.append(StemAction.from_vector(sample))
        idx += 1
    actions = actions[: max(1, n_candidates)]

    def _novelty_delta(act: StemAction) -> float:
        if not counts:
            return 0.0
        sig = action_signature(act)
        c = counts.get(sig, 0)
        if c >= 2:
            return -1.0
        if sig == last_sig:
            return -0.08
        if c == 0:
            return 0.04
        return 0.0

    evaluated = [
        evaluate_candidate(
            pair,
            stems_a,
            stems_b,
            act,
            critic,
            taste_model,
            harmonic_compat=pair_features[-1],
        )
        for act in actions
    ]
    evaluated.sort(
        key=lambda item: item.total_score + _novelty_delta(item.action),
        reverse=True,
    )
    return evaluated[0], evaluated


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def record_duel(
    pair_label: str,
    features_a: list[float],
    features_b: list[float],
    winner: str,
    *,
    duels_path: Path = DUELS_PATH,
    model_path: Path = TASTE_MODEL_PATH,
) -> BradleyTerryTasteModel:
    """Enregistre un duel ('a', 'b', ou 'tie') et réentraîne le modèle de goût."""
    if winner not in ("a", "b", "tie"):
        raise ValueError(f"Gagnant invalide: {winner}")
    append_jsonl(
        duels_path,
        {
            "id": uuid.uuid4().hex[:12],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "pair": pair_label,
            "features_a": features_a,
            "features_b": features_b,
            "winner": winner,
        },
    )
    model = BradleyTerryTasteModel()
    model.fit(load_jsonl(duels_path))
    model.save(model_path)
    return model


def record_experience(
    pair_label: str,
    pair_features: list[float],
    best: CandidateResult,
    *,
    experiences_path: Path = EXPERIENCES_PATH,
    policy_path: Path = POLICY_MODEL_PATH,
) -> StemPolicyModel:
    """Sauvegarde la meilleure transition trouvée et réentraîne la Policy."""
    append_jsonl(
        experiences_path,
        {
            "id": uuid.uuid4().hex[:12],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "pair": pair_label,
            "pair_features": pair_features,
            "action": [round(float(v), 5) for v in best.action.to_vector()],
            "score": round(best.total_score, 5),
            "vocal_overlap": round(best.plan.vocal_overlap, 5),
            "critic_overall": round(best.report.overall, 5),
        },
    )
    policy = StemPolicyModel()
    policy.fit(load_jsonl(experiences_path))
    policy.save(policy_path)
    return policy
