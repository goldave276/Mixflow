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
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import settings
from .critic import CriticReport, TransitionCritic
from .harmony import harmonic_compatibility
from .stem_mix import StemAction, StemPlan, build_stem_plan, mix_stems, plan_stem_transition
from .stem_policy_nn import (
    LOOKAHEAD_DIM,
    TEMPORAL_CHANNELS,
    TEMPORAL_STEPS,
    StemPolicyNet,
    export_policy_onnx,
    export_state_dict_json,
    extract_temporal_envelopes,
    load_state_dict_json,
    predict_action,
    train_policy_net,
)
from .transition_lab import LAB_SR, PairWindows

MIN_DUELS_FOR_TASTE = 3
MIN_EXPERIENCES_FOR_POLICY = 4

DUELS_PATH = settings.transition_model_path.with_name("transition_duels.jsonl")
TASTE_MODEL_PATH = settings.transition_model_path.with_name("taste_model.json")
EXPERIENCES_PATH = settings.transition_model_path.with_name("self_play_experiences.jsonl")
POLICY_MODEL_PATH = settings.transition_model_path.with_name("stem_policy.json")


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


def extract_pair_features(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> list[float]:
    """10 descripteurs scalaires de la paire (A, B) sur la fenêtre de transition."""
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
    ]


def extract_outcome_features(
    plan: StemPlan,
    report: CriticReport,
    action: StemAction,
) -> list[float]:
    """18 descripteurs scalaires d'une transition rendue (6 métriques + 12 outils stems/FX)."""
    return [
        round(float(plan.vocal_overlap), 5),
        round(float(report.scores["rhythm"]), 5),
        round(float(report.scores["bass"]), 5),
        round(float(report.scores["loudness"]), 5),
        round(float(report.scores["headroom"]), 5),
        round(float(report.scores["stereo"]), 5),
        *[round(float(v), 5) for v in action.to_full_vector()],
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


def _duel_reference_alignment(pair: PairWindows, action: StemAction) -> float:
    """Neutralisé pour ne plus imposer de coupe vocale précoce ni de trou rythmique."""
    return 0.0


def evaluate_candidate(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
    critic: TransitionCritic,
    taste_model: "BradleyTerryTasteModel | None" = None,
    harmony_score: float | None = None,
) -> CandidateResult:
    """Rend une action sur les stems et la note via l'Oreille interne + modèle de goût."""
    clamped = action.clamped()
    plan = build_stem_plan(pair, stems_a, stems_b, clamped, harmony_score=harmony_score)
    mix = mix_stems(stems_a, stems_b, plan)
    report = critic.score(mix, pair.sr)
    outcome = extract_outcome_features(plan, report, clamped)
    taste = taste_model.score(outcome) if taste_model is not None else 0.5

    vocal_score = float(np.clip(1.0 - plan.vocal_overlap * 5.0, 0.0, 1.0))
    # Pénalité dure en cas de clipping, dérive rythmique, collision de basses ou trou de volume.
    safety_penalty = 0.0
    if report.scores["headroom"] < 0.7:
        safety_penalty += 0.35
    if pair.tempo_matched and report.scores["rhythm"] < 0.55:
        safety_penalty += 0.35
    if pair.tempo_matched and report.scores["rhythm"] < 0.30:
        safety_penalty += 0.25
    if not pair.tempo_matched:
        # Sans verrouillage BPM, pénaliser le chevauchement prolongé des batteries et mélodies.
        safety_penalty += 0.16 * float(np.clip((clamped.drums_swap_width - 1.0) / 3.0, 0.0, 1.0))
        safety_penalty += 0.14 * float(np.clip((clamped.other_overlap - 0.40) / 0.60, 0.0, 1.0))
        if pair.trans_beats > 16:
            safety_penalty += 0.25
    if report.scores["loudness"] < 0.5:
        safety_penalty += 0.20
    if report.scores["bass"] < 0.35:
        safety_penalty += 0.25

    total = (
        0.45 * report.overall
        + 0.35 * vocal_score
        + 0.20 * taste
        + _duel_reference_alignment(pair, clamped)
        - safety_penalty
        - 0.22 * plan.vocal_boundary_cost
    )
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

    @staticmethod
    def _pad_outcome(features: list[float] | np.ndarray, target_dim: int = 18) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float64).ravel()
        if arr.size >= target_dim:
            return arr[:target_dim]
        return np.pad(arr, (0, target_dim - arr.size), constant_values=0.0)

    def fit(self, duels: list[dict[str, Any]]) -> bool:
        usable = [d for d in duels if d.get("winner") in ("a", "b", "neither", "tie")]
        self.duel_count = len(usable)
        if len(usable) < MIN_DUELS_FOR_TASTE:
            self.coef = None
            return False

        all_fa = [self._pad_outcome(d["features_a"]) for d in usable]
        all_fb = [self._pad_outcome(d["features_b"]) for d in usable]
        ref_clean = np.asarray(
            [0.0, 0.92, 0.92, 0.92, 1.0, 0.92, 0.5, 4.0, 0.5, 2.0, 0.625, 0.35, 0.60, 4.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaler.fit(np.vstack(all_fa + all_fb + [ref_clean]))
        scale = np.maximum(scaler.scale_, 0.05)

        z_ref = (ref_clean - scaler.mean_) / scale
        x_rows: list[np.ndarray] = []
        y_rows: list[int] = []
        weights: list[float] = []
        for duel, fa, fb in zip(usable, all_fa, all_fb):
            za = (fa - scaler.mean_) / scale
            zb = (fb - scaler.mean_) / scale
            winner = duel["winner"]
            if winner == "neither":
                for bad_z in (za, zb):
                    diff = z_ref - bad_z
                    x_rows.extend((diff, -diff))
                    y_rows.extend((1, 0))
                    weights.extend((1.0, 1.0))
                continue
            if winner == "tie":
                # Égalité : A et B ont une qualité proche, on attire les deux vers un équilibre neutre sans biais A/B.
                for good_z in (za, zb):
                    diff = good_z - z_ref
                    x_rows.extend((diff, -diff))
                    y_rows.extend((1, 0))
                    weights.extend((0.25, 0.25))
                continue
            diff = (za - zb) if winner == "a" else (zb - za)
            x_rows.extend((diff, -diff))
            y_rows.extend((1, 0))
            weights.extend((1.0, 1.0))

        x = np.vstack(x_rows)
        y = np.asarray(y_rows, dtype=np.int64)
        clf = LogisticRegression(C=0.5, max_iter=500, fit_intercept=False)
        clf.fit(x, y, sample_weight=np.asarray(weights, dtype=np.float64))
        self.mean = scaler.mean_
        self.scale = scale
        self.coef = clf.coef_[0]
        return True

    def score(self, outcome_features: list[float]) -> float:
        if not self.ready or self.coef is None or self.mean is None or self.scale is None:
            return 0.5
        coef = self.coef.copy()
        # Contrainte de bon sens physique : le modèle de goût ne doit jamais récompenser
        # une collision vocale (indice 0) ni pénaliser la stabilité rythmique/technique (1..5).
        coef[0] = min(0.0, coef[0])
        coef[1:6] = np.maximum(0.0, coef[1:6])
        x = (self._pad_outcome(outcome_features, self.mean.size) - self.mean) / self.scale
        logit = float(np.clip(np.dot(coef, x), -12.0, 12.0))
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
    """Cerveau PyTorch prédisant `StemAction` depuis la paire (A, B), ses enveloppes stems et C."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.net: StemPolicyNet | None = None
        self.experience_count: int = 0

    @property
    def ready(self) -> bool:
        return self.net is not None and self.experience_count >= MIN_EXPERIENCES_FOR_POLICY

    def fit(self, experiences: list[dict[str, Any]], *, epochs: int = 80) -> bool:
        self.experience_count = len(experiences)
        if len(experiences) < MIN_EXPERIENCES_FOR_POLICY:
            self.net = None
            return False
        x = np.asarray([e["pair_features"] for e in experiences], dtype=np.float32)
        action_rows: list[list[float]] = []
        for e in experiences:
            act_row = [float(v) for v in e["action"]]
            if len(act_row) == 8:
                act_row.extend([0.0, 0.0, 0.0, 0.0])
            action_rows.append(act_row[:12])
        y = np.asarray(action_rows, dtype=np.float32)
        weights = np.asarray(
            [max(0.1, float(e.get("score", 0.5))) for e in experiences],
            dtype=np.float32,
        )
        envelopes = np.stack(
            [
                np.asarray(e["temporal_envelopes"], dtype=np.float32)
                if "temporal_envelopes" in e and e["temporal_envelopes"] is not None
                else np.zeros((TEMPORAL_CHANNELS, TEMPORAL_STEPS), dtype=np.float32)
                for e in experiences
            ],
            axis=0,
        )
        lookahead = np.stack(
            [
                np.asarray(e["lookahead"], dtype=np.float32)
                if "lookahead" in e and e["lookahead"] is not None
                else np.zeros(LOOKAHEAD_DIM, dtype=np.float32)
                for e in experiences
            ],
            axis=0,
        )
        net, mean, scale = train_policy_net(
            x,
            envelopes,
            lookahead,
            y,
            weights,
            epochs=epochs,
        )
        self.net = net
        self.mean = mean
        self.scale = scale
        return True

    def predict(
        self,
        pair_features: Sequence[float],
        envelopes: np.ndarray | None = None,
        lookahead: Sequence[float] | None = None,
    ) -> StemAction:
        if not self.ready or self.net is None or self.mean is None or self.scale is None:
            return StemAction()
        return predict_action(
            self.net,
            self.mean,
            self.scale,
            pair_features,
            envelopes=envelopes,
            lookahead=lookahead,
        )

    def save(self, path: Path = POLICY_MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mixflow.stem-policy.v2",
            "engine": "pytorch",
            "experience_count": self.experience_count,
            "ready": self.ready,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
            "state_dict": export_state_dict_json(self.net) if self.net is not None else None,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = POLICY_MODEL_PATH) -> "StemPolicyModel":
        model = cls()
        if not path.is_file():
            return model
        data = json.loads(path.read_text(encoding="utf-8"))
        model.experience_count = int(data.get("experience_count", 0))
        if data.get("schema") == "mixflow.stem-policy.v2" and data.get("state_dict") is not None:
            model.mean = np.asarray(data["mean"], dtype=np.float32)
            model.scale = np.asarray(data["scale"], dtype=np.float32)
            model.net = load_state_dict_json(data["state_dict"])
        return model

    def export_onnx(self, path: Path) -> Path:
        if self.net is None:
            raise RuntimeError("Aucun réseau PyTorch prêt à exporter en ONNX")
        return export_policy_onnx(self.net, path)


def transition_signature(pair: PairWindows, action: StemAction) -> str:
    """Signature discrète d'une transition pour l'anti-répétition (max 2 fois)."""
    if not pair.tempo_matched or pair.trans_beats <= 16:
        dur_bucket = "short_cut"
    elif pair.trans_beats >= 48:
        dur_bucket = "long_mashup"
    else:
        dur_bucket = "medium_blend"

    if action.bass_swap_pos <= 0.40 and action.drums_swap_pos >= 0.60:
        rhythm_lead = "early_bass_late_drums"
    elif abs(action.bass_swap_pos - action.drums_swap_pos) <= 0.10:
        rhythm_lead = "tight_swap"
    elif action.drums_swap_pos < action.bass_swap_pos:
        rhythm_lead = "drums_first"
    else:
        rhythm_lead = "bass_first"

    breathing = action.b_vocal_in_pos - action.a_vocal_out_pos
    if breathing >= 0.18:
        vocal_style = "breathing_gap"
    elif action.a_vocal_out_pos >= 0.65 and action.b_vocal_in_pos <= 0.35:
        vocal_style = "vocal_carry"
    else:
        vocal_style = "call_response"

    if action.loop_a_beats >= 2.0:
        fx_style = f"loop{int(action.loop_a_beats)}"
    elif action.a_echo_throw >= 0.35:
        fx_style = "echo_throw"
    elif action.a_hpf_sweep >= 0.35:
        fx_style = "hpf_sweep"
    elif action.b_lpf_intro >= 0.35:
        fx_style = "lpf_intro"
    else:
        fx_style = "clean"
    return f"{dur_bucket}:{rhythm_lead}:{vocal_style}:{fx_style}"


class TransitionHistoryTracker:
    """Mémoire glissante interdisant de rejouer plus de `max_repeats` fois la même signature."""

    def __init__(self, window: int = 8, max_repeats: int = 2) -> None:
        self.window = max(2, int(window))
        self.max_repeats = max(1, int(max_repeats))
        self._history: deque[str] = deque(maxlen=self.window)

    def count(self, signature: str) -> int:
        return sum(1 for item in self._history if item == signature)

    def is_blocked(self, signature: str) -> bool:
        return self.count(signature) >= self.max_repeats

    def record(self, signature: str) -> None:
        self._history.append(signature)

    def recent(self) -> list[str]:
        return list(self._history)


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
    recent_signatures: Sequence[str] | None = None,
    max_repeats: int = 2,
    lookahead_c: Sequence[float] | None = None,
    intent: str = "auto",
) -> tuple[CandidateResult, list[CandidateResult]]:
    """Explore des variations autour de la Policy et garde le meilleur résultat."""
    pair_features = extract_pair_features(pair, stems_a, stems_b)
    envelopes = extract_temporal_envelopes(
        stems_a,
        stems_b,
        pair.lead_n,
        pair.lead_n + pair.trans_n,
    )
    if lookahead_c is None:
        tail_start = pair.lead_n + pair.trans_n
        lookahead_c = [
            float(np.clip(np.sqrt(np.mean(stems_b[name][:, tail_start:] ** 2)) * 4.0, 0.0, 1.0))
            if stems_b[name].shape[1] > tail_start + 16
            else 0.0
            for name in ("drums", "bass", "other", "vocals")
        ]
    center = (
        policy.predict(pair_features, envelopes=envelopes, lookahead=lookahead_c)
        if policy is not None
        else StemAction()
    )
    vocal_plan = plan_stem_transition(pair, stems_a, stems_b)
    anchor_a_out = float(np.clip(vocal_plan.a_vocal_out_beat / float(max(1, pair.trans_beats)), 0.125, 1.0))
    anchor_b_in = float(np.clip(vocal_plan.b_vocal_in_beat / float(max(1, pair.trans_beats)), 0.0, 0.875))
    center_vec = center.to_full_vector()
    anchor_vec = center_vec.copy()
    anchor_vec[5] = anchor_a_out
    anchor_vec[6] = anchor_b_in
    if pair.trans_beats >= 40:
        anchor_vec[7] = max(anchor_vec[7], 6.5)

    noise_scales = np.asarray([0.15, 1.5, 0.15, 1.2, 0.25, 0.25, 0.25, 1.6, 0.28, 0.28, 0.28, 1.2], dtype=np.float64)
    effective_originality = float(originality)
    if intent in ("build_peak", "surprise_switch"):
        effective_originality = max(effective_originality, 0.55)
    explore_mult = 1.0 + max(0.0, effective_originality) * 0.6
    low_bounds = np.asarray([0.25, 0.5, 0.25, 0.5, 0.25, 0.125, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    high_bounds = np.asarray([0.75, 8.0, 0.75, 6.0, 1.0, 1.0, 0.875, 10.0, 1.0, 1.0, 1.0, 4.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    harmony_score = None
    other_a = stems_a["other"][:, pair.lead_n : pair.lead_n + pair.trans_n]
    other_b = stems_b["other"][:, pair.lead_n : pair.lead_n + pair.trans_n]
    if other_a.shape[1] >= 2048 and other_b.shape[1] >= 2048 and float(np.max(np.abs(other_a))) > 1e-4 and float(np.max(np.abs(other_b))) > 1e-4:
        harmony_score = harmonic_compatibility(other_a, other_b, pair.sr)[0]
    actions: list[StemAction] = [StemAction.from_vector(anchor_vec), center]
    if pair.trans_beats >= 48:
        # Candidat inspiré directement de duel_2 / duel_33 : basse tôt, respiration vocale, drums décalés.
        ref_vec = np.asarray(
            [
                0.72,
                4.0,
                0.35,
                4.5,
                0.35,
                min(0.35, anchor_a_out),
                max(0.60, anchor_b_in),
                6.0,
            ],
            dtype=np.float64,
        )
        actions.append(StemAction.from_vector(ref_vec))
    # Candidat « Relais décalé » : évite de couper voix, basse et batterie de A au même instant.
    actions.append(
        StemAction(
            drums_swap_pos=0.32,
            drums_swap_width=3.0,
            bass_swap_pos=0.50,
            bass_swap_width=2.5,
            other_overlap=0.82,
            a_vocal_out_pos=min(0.62, max(anchor_a_out, 0.55)),
            b_vocal_in_pos=max(0.70, anchor_b_in),
            vocal_ramp_beats=4.0,
            a_echo_throw=0.65,
            b_lpf_intro=0.65,
        ).clamped()
    )
    actions.append(
        StemAction(
            drums_swap_pos=0.68,
            drums_swap_width=3.0,
            bass_swap_pos=0.44,
            bass_swap_width=2.5,
            other_overlap=0.88,
            a_vocal_out_pos=min(0.35, anchor_a_out),
            b_vocal_in_pos=max(0.55, anchor_b_in),
            vocal_ramp_beats=4.0,
            a_hpf_sweep=0.70,
            loop_a_beats=2.0 if pair.trans_beats >= 24 else 0.0,
        ).clamped()
    )
    # Option : garder la voix/mélodie de A tardivement sur l'intro instrumentale de B (sans imposer).
    actions.append(
        StemAction(
            drums_swap_pos=0.35,
            drums_swap_width=3.0,
            bass_swap_pos=0.48,
            bass_swap_width=2.5,
            other_overlap=0.92,
            a_vocal_out_pos=max(0.78, anchor_a_out),
            b_vocal_in_pos=max(0.82, anchor_b_in),
            vocal_ramp_beats=4.0,
            a_echo_throw=0.65,
            b_lpf_intro=0.45,
        ).clamped()
    )
    # Option : léger tuilage vocal contrôlé (voix B entre avant la sortie complète de A).
    actions.append(
        StemAction(
            drums_swap_pos=0.40,
            drums_swap_width=3.0,
            bass_swap_pos=0.52,
            bass_swap_width=2.5,
            other_overlap=0.85,
            a_vocal_out_pos=0.68,
            b_vocal_in_pos=0.58,
            vocal_ramp_beats=4.0,
            a_hpf_sweep=0.55,
            a_echo_throw=0.50,
        ).clamped()
    )
    if not pair.tempo_matched:
        # Option Open-Format courte : relais net batterie/basse avec écho + HPF quand les BPM diffèrent (> 8 %).
        actions.append(
            StemAction(
                drums_swap_pos=0.50,
                drums_swap_width=0.5,
                bass_swap_pos=0.50,
                bass_swap_width=0.5,
                other_overlap=0.25,
                a_vocal_out_pos=0.42,
                b_vocal_in_pos=0.56,
                vocal_ramp_beats=2.0,
                a_hpf_sweep=0.65,
                a_echo_throw=0.70,
            ).clamped()
        )
    for idx in range(max(0, n_candidates - len(actions))):
        if effective_originality > 0.0 and idx % 3 == 2:
            # Exploration créative en gardant les échanges drums/basse groupés (sans trou rythmique).
            sample = rng.uniform(low_bounds, high_bounds)
            sample[0] = float(np.clip(sample[0], 0.35, 0.68))
            sample[2] = float(np.clip(sample[0] + rng.uniform(-0.14, 0.14), 0.32, 0.70))
            sample[3] = float(np.clip(sample[3], 2.0, 4.0))
            if idx % 2 == 0:
                sample[5] = float(np.clip(anchor_a_out + rng.normal(0.0, 0.06), 0.125, 1.0))
                sample[6] = float(np.clip(anchor_b_in + rng.normal(0.0, 0.06), 0.0, 0.875))
        else:
            if idx % 5 == 4:
                # Redémarrage diversifié pour éviter de s'enfermer dans un optimum local.
                base = StemAction().to_full_vector()
                scale = noise_scales * 1.4 * explore_mult
            elif idx % 2 == 0:
                base = anchor_vec
                scale = noise_scales * np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.3, 0.8, 1.0, 1.0, 1.0, 1.0]) * explore_mult
            else:
                base = center_vec
                scale = noise_scales * explore_mult
            sample = base + rng.normal(0.0, scale)
        act = StemAction.from_vector(sample)
        if effective_originality > 0.0 and idx % 2 == 1 and (act.a_hpf_sweep + act.a_echo_throw + act.b_lpf_intro) < 0.15:
            # Exploration libre sur les 4 outils FX quand le centre n'en propose aucun.
            act = StemAction(
                drums_swap_pos=act.drums_swap_pos,
                drums_swap_width=act.drums_swap_width,
                bass_swap_pos=act.bass_swap_pos,
                bass_swap_width=act.bass_swap_width,
                other_overlap=act.other_overlap,
                a_vocal_out_pos=act.a_vocal_out_pos,
                b_vocal_in_pos=act.b_vocal_in_pos,
                vocal_ramp_beats=act.vocal_ramp_beats,
                a_hpf_sweep=float(rng.uniform(0.55, 0.95)) if rng.random() < 0.6 else 0.0,
                a_echo_throw=float(rng.uniform(0.55, 0.95)) if rng.random() < 0.6 else 0.0,
                b_lpf_intro=float(rng.uniform(0.55, 0.95)) if rng.random() < 0.55 else 0.0,
                loop_a_beats=float(rng.choice((0.0, 2.0, 4.0))) if pair.trans_beats >= 24 else 0.0,
            ).clamped()
        actions.append(act)
    actions = actions[: max(1, n_candidates)]

    evaluated = [
        evaluate_candidate(pair, stems_a, stems_b, act, critic, taste_model, harmony_score=harmony_score)
        for act in actions
    ]
    def _intent_bonus(item: CandidateResult) -> float:
        # Bonus léger d'intention RIOT ; ne contourne jamais les pénalités du Critic.
        if intent == "breathe_contrast":
            breathing = item.action.b_vocal_in_pos - item.action.a_vocal_out_pos
            return 0.025 if (breathing >= 0.18 or item.action.a_echo_throw >= 0.35) else 0.0
        if intent == "build_peak":
            return 0.020 if (item.action.a_hpf_sweep >= 0.35 or item.action.b_lpf_intro >= 0.35) else 0.0
        if intent == "surprise_switch":
            return 0.025 if (item.action.loop_a_beats >= 2.0 or item.action.a_echo_throw >= 0.35) else 0.0
        return 0.0

    history = list(recent_signatures or ())
    counts: dict[str, int] = {}
    for sig in history:
        counts[sig] = counts.get(sig, 0) + 1
    unblocked = [
        item for item in evaluated
        if counts.get(transition_signature(pair, item.action), 0) < max_repeats
    ]
    pool = unblocked if unblocked else evaluated
    pool.sort(
        key=lambda item: (
            item.total_score
            + _intent_bonus(item)
            + (0.035 if history and counts.get(transition_signature(pair, item.action), 0) == 0 else 0.0)
        ),
        reverse=True,
    )
    evaluated.sort(key=lambda item: item.total_score, reverse=True)
    return pool[0], evaluated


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
    """Enregistre un duel ('a', 'b', 'tie', ou 'neither') et réentraîne le modèle de goût."""
    if winner not in ("a", "b", "tie", "neither"):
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
    temporal_envelopes: np.ndarray | None = None,
    lookahead: Sequence[float] | None = None,
) -> StemPolicyModel:
    """Sauvegarde la meilleure transition trouvée et réentraîne la Policy PyTorch."""
    row: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "pair": pair_label,
        "pair_features": pair_features,
        "action": [round(float(v), 5) for v in best.action.to_full_vector()],
        "score": round(best.total_score, 5),
        "vocal_overlap": round(best.plan.vocal_overlap, 5),
        "critic_overall": round(best.report.overall, 5),
    }
    if temporal_envelopes is not None:
        row["temporal_envelopes"] = np.round(temporal_envelopes, 4).tolist()
    if lookahead is not None:
        row["lookahead"] = [round(float(v), 4) for v in lookahead]
    append_jsonl(experiences_path, row)
    policy = StemPolicyModel()
    policy.fit(load_jsonl(experiences_path))
    policy.save(policy_path)
    return policy
