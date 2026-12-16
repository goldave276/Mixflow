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
import shutil
import uuid
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import settings
from .critic import CriticReport, TransitionCritic
from .harmony import harmonic_compatibility
from .stem_mix import (
    CREATIVE_ARCHETYPES,
    DISCRETE_ARCHETYPES,
    SOBER_ARCHETYPES,
    CreativeTool,
    StemAction,
    StemPlan,
    _choose_stem_handoff_beat,
    build_stem_plan,
    mix_stems,
    passes_archetype_invariants,
    plan_stem_transition,
)
from .stem_policy_nn import (
    LOOKAHEAD_DIM,
    TEMPORAL_CHANNELS,
    TEMPORAL_STEPS,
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
OUTCOME_FEATURE_DIM = 21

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
    tool_chain: Sequence[CreativeTool] = (),
) -> list[float]:
    """21 descripteurs : rendu physique, action stems et empreinte créative."""
    tool_count = min(1.0, len(tool_chain) / 3.0)
    tool_intensity = (
        float(np.mean([tool.intensity for tool in tool_chain]))
        if tool_chain
        else 0.0
    )
    tool_diversity = min(1.0, len({tool.kind for tool in tool_chain}) / 3.0)
    return [
        round(float(plan.vocal_overlap), 5),
        round(float(report.scores["rhythm"]), 5),
        round(float(report.scores["bass"]), 5),
        round(float(report.scores["loudness"]), 5),
        round(float(report.scores["headroom"]), 5),
        round(float(report.scores["stereo"]), 5),
        *[round(float(v), 5) for v in action.to_full_vector()],
        round(tool_count, 5),
        round(tool_intensity, 5),
        round(tool_diversity, 5),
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
    tool_chain: tuple[CreativeTool, ...] = ()
    tension_cut_beats: float = 0.0
    transition_mode: str = "relay_cut"
    transition_beats: float = 0.0


def _position_bucket(position: float) -> str:
    value = float(np.clip(position, 0.0, 0.999999))
    if value < 0.34:
        return "early"
    if value < 0.67:
        return "middle"
    return "late"


def _comment_issue_tags(comment: str) -> set[str]:
    text = str(comment or "").lower()
    tags: set[str] = set()
    if any(token in text for token in ("drum", "batter", "percu")):
        tags.add("drums")
    if any(token in text for token in ("vocal", "voix", "chant")):
        tags.add("vocals")
    if any(token in text for token in ("other", "autre", "élément", "element")):
        tags.add("other")
    if any(token in text for token in ("bass", "basse")):
        tags.add("bass")
    if any(token in text for token in ("outil", "effet", "stutter", "hach")):
        tags.add("tools")
    return tags


DUEL_REASON_TAGS: tuple[str, ...] = (
    "entree_trop_longue",
    "voix_decalee",
    "drums_decales",
    "basses_empilees",
    "trop_de_superposition",
    "coupe_brutale",
    "artefacts_stems",
    "juste_un_crossfade",
    "relais_reussi",
)

_REASON_TAG_TO_STEM: dict[str, tuple[str, ...]] = {
    "entree_trop_longue": ("other", "vocals"),
    "voix_decalee": ("vocals",),
    "drums_decales": ("drums",),
    "basses_empilees": ("bass",),
    "trop_de_superposition": ("other", "vocals"),
    "coupe_brutale": ("drums", "tools"),
    "artefacts_stems": ("tools",),
    "juste_un_crossfade": ("other", "bass"),
    "relais_reussi": ("drums", "bass"),
}


def _gesture_keys(
    *,
    transition_mode: str,
    tools: Sequence[CreativeTool | dict[str, Any]],
    tension_cut_beats: float,
    transition_beats: float,
    action: Sequence[float] | np.ndarray | None = None,
) -> tuple[str, ...]:
    """Retourne des catégories stables pour apprendre les gestes, sans figer les choix."""
    total = max(1.0, float(transition_beats))
    if total <= 1.0:
        observed_end = 0.0
        for raw_tool in tools:
            if isinstance(raw_tool, CreativeTool):
                observed_end = max(observed_end, raw_tool.start_beat + raw_tool.duration_beats)
            elif isinstance(raw_tool, dict):
                observed_end = max(
                    observed_end,
                    float(raw_tool.get("startBeat", raw_tool.get("start_beat", 0.0)))
                    + float(raw_tool.get("durationBeats", raw_tool.get("duration_beats", 0.0))),
                )
        total = max(1.0, observed_end * 1.25)
    keys = [
        f"mode:{transition_mode}",
        "handoff:cut" if tension_cut_beats >= 0.5 else "handoff:blend",
        f"duration:{'short' if total <= 16 else 'medium' if total <= 32 else 'long'}",
    ]
    if action is not None:
        vector = np.asarray(action, dtype=np.float64).ravel()
        if vector.size >= 7:
            keys.extend(
                (
                    f"action:drums:{_position_bucket(vector[0])}",
                    f"action:bass:{_position_bucket(vector[2])}",
                    f"action:vocal_out:{_position_bucket(vector[5])}",
                    f"action:vocal_in:{_position_bucket(vector[6])}",
                )
            )
    if not tools:
        keys.append("tools:none")
    for raw_tool in tools:
        if isinstance(raw_tool, CreativeTool):
            kind = raw_tool.kind
            target = raw_tool.target
            start = raw_tool.start_beat
            duration = raw_tool.duration_beats
        else:
            kind = str(raw_tool.get("kind", "unknown"))
            target = str(raw_tool.get("target", "unknown"))
            start = float(raw_tool.get("startBeat", raw_tool.get("start_beat", 0.0)))
            duration = float(raw_tool.get("durationBeats", raw_tool.get("duration_beats", 0.0)))
        stem = target.split("_", 1)[-1] if "_" in target else target
        position = _position_bucket(start / total)
        keys.extend(
            (
                f"tool:{kind}",
                f"tool_target:{kind}:{target}",
                f"tool_stem:{kind}:{stem}",
                f"tool_position:{kind}:{position}",
                f"tool_length:{kind}:{_position_bucket(duration / max(1.0, total * 0.25))}",
                f"has_tool_stem:{stem}",
            )
        )
    return tuple(dict.fromkeys(keys))


class DuelGestureMemory:
    """Mémoire légère des gestes aimés/rejetés dans les duels.

    Elle ne bloque aucun outil : elle ajoute seulement un biais borné au
    classement, afin que le système puisse encore prendre des risques.
    """

    def __init__(self, duels: Sequence[dict[str, Any]] = ()) -> None:
        self._stats: dict[str, list[float]] = {}
        self.observations = 0
        self._fit(duels)

    @classmethod
    def load(
        cls,
        path: Path = DUELS_PATH,
        experiences_path: Path = EXPERIENCES_PATH,
    ) -> "DuelGestureMemory":
        memory = cls(load_jsonl(path))
        # Les expériences gagnantes antérieures ne possèdent pas toujours les
        # deux côtés du duel. Elles servent néanmoins de prior positif faible,
        # afin que la nouvelle mémoire démarre avec l'historique déjà appris.
        for experience in load_jsonl(experiences_path):
            tools = experience.get("creative_tools", [])
            if not isinstance(tools, list):
                tools = []
            keys = _gesture_keys(
                transition_mode=str(experience.get("transition_mode", "relay_cut")),
                tools=tools,
                tension_cut_beats=float(experience.get("tension_cut_beats", 0.0)),
                transition_beats=float(experience.get("transition_beats", 0.0)),
                action=experience.get("action"),
            )
            weight = float(np.clip(0.20 + 0.25 * float(experience.get("score", 0.5)), 0.20, 0.50))
            for key in keys:
                memory._add(key, 1.0, weight)
            memory.observations += 1
        return memory

    @staticmethod
    def _signal(winner: str, side: str) -> float:
        if winner == "tie":
            return 0.0
        if winner == "neither":
            return -1.0
        return 1.0 if winner == side else -1.0

    def _add(self, key: str, signal: float, weight: float) -> None:
        stats = self._stats.setdefault(key, [0.0, 0.0])
        stats[0] += float(signal) * float(weight)
        stats[1] += float(weight)

    def _fit(self, duels: Sequence[dict[str, Any]]) -> None:
        for duel in duels:
            winner = str(duel.get("winner", ""))
            if winner not in ("a", "b", "tie", "neither"):
                continue
            try:
                rating = float(duel.get("rating")) if duel.get("rating") is not None else 6.0
            except (TypeError, ValueError):
                rating = 6.0
            weight = float(np.clip(0.45 + 0.10 * rating, 0.45, 1.45))
            comment_tags = _comment_issue_tags(str(duel.get("comment", "")))
            raw_reason_tags = duel.get("reason_tags", ())
            reason_tags = (
                tuple(str(tag) for tag in raw_reason_tags if str(tag) in DUEL_REASON_TAGS)
                if isinstance(raw_reason_tags, (list, tuple))
                else ()
            )
            for side in ("a", "b"):
                decision = duel.get(f"transition_{side}")
                if not isinstance(decision, dict):
                    continue
                tools = decision.get("creative_tools", decision.get("tools", []))
                if not isinstance(tools, list):
                    tools = []
                mode_name = str(decision.get("transition_mode", duel.get(f"archetype_{side}", "relay_cut")))
                keys = _gesture_keys(
                    transition_mode=mode_name,
                    tools=tools,
                    tension_cut_beats=float(decision.get("tension_cut_beats", 0.0)),
                    transition_beats=float(decision.get("transition_beats", 0.0)),
                    action=decision.get("action"),
                )
                signal = self._signal(winner, side)
                self.observations += 1
                for key in keys:
                    self._add(key, signal, weight)
                if signal < 0.0:
                    # Un commentaire négatif devient une pénalité ciblée sur
                    # les candidats qui réutilisent le même stem-outil.
                    for tag in comment_tags:
                        if f"has_tool_stem:{tag}" in keys:
                            self._add(f"comment_stem:{tag}", signal, weight * 0.8)
                for tag in reason_tags:
                    if tag == "relais_reussi":
                        if signal > 0.0:
                            self._add(f"tag:{tag}", 1.0, weight * 0.7)
                            self._add(f"mode_tag:{mode_name}:{tag}", 1.0, weight * 0.9)
                            for stem_hint in _REASON_TAG_TO_STEM[tag]:
                                self._add(f"reason_stem:{stem_hint}", 1.0, weight * 0.5)
                    elif signal < 0.0:
                        self._add(f"tag:{tag}", -1.0, weight * 0.7)
                        self._add(f"mode_tag:{mode_name}:{tag}", -1.0, weight * 0.9)
                        for stem_hint in _REASON_TAG_TO_STEM.get(tag, ()):
                            self._add(f"reason_stem:{stem_hint}", -1.0, weight * 0.6)
                            if f"has_tool_stem:{stem_hint}" in keys:
                                self._add(f"comment_stem:{stem_hint}", -1.0, weight * 0.8)

    def score(self, candidate: CandidateResult) -> float:
        keys = _gesture_keys(
            transition_mode=candidate.transition_mode,
            tools=candidate.tool_chain,
            tension_cut_beats=candidate.tension_cut_beats,
            transition_beats=candidate.transition_beats,
            action=candidate.action.to_full_vector(),
        )
        candidate_keys = list(keys)
        for tag in DUEL_REASON_TAGS:
            candidate_keys.append(f"mode_tag:{candidate.transition_mode}:{tag}")
            candidate_keys.append(f"tag:{tag}")
        if candidate.action.bass_swap_width > 2.5:
            candidate_keys.append("reason_stem:bass")
        if candidate.action.drums_swap_width > 2.5 or candidate.transition_mode == "drum_relay":
            candidate_keys.append("reason_stem:drums")
        if candidate.action.other_overlap > 0.45:
            candidate_keys.append("reason_stem:other")
        if candidate.action.vocal_ramp_beats > 4.0:
            candidate_keys.append("reason_stem:vocals")
        if candidate.tool_chain or candidate.tension_cut_beats >= 0.5:
            candidate_keys.append("reason_stem:tools")
        values: list[float] = []
        for key in candidate_keys:
            if key.startswith("has_tool_stem:"):
                tag = key.split(":", 1)[1]
                keys_to_read = (key, f"comment_stem:{tag}")
            else:
                keys_to_read = (key,)
            for read_key in keys_to_read:
                signal, total = self._stats.get(read_key, (0.0, 0.0))
                if total > 0.0:
                    confidence = min(1.0, total / 3.0)
                    values.append(float(np.clip(signal / total, -1.0, 1.0)) * confidence)
        return float(np.clip(np.mean(values), -1.0, 1.0)) if values else 0.0


def _duel_reference_alignment(pair: PairWindows, action: StemAction) -> float:
    """Neutralisé pour ne plus imposer de coupe vocale précoce ni de trou rythmique."""
    return 0.0


def build_creative_tool_chain(
    pair: PairWindows,
    action: StemAction,
    *,
    risk: float = 0.0,
    seed: int = 0,
    candidate_index: int = 0,
) -> tuple[CreativeTool, ...]:
    """Propose une petite chaîne d'effets, bornée et différente par candidat.

    Cette exploration reste hors du vecteur `StemAction` pour ne pas invalider les
    modèles déjà entraînés. Le Critic reste l'arbitre : un effet inventif mais
    mauvais ne gagne pas simplement parce qu'il est risqué.
    """
    risk_ratio = float(np.clip(float(risk) / 100.0, 0.0, 1.0))
    if risk_ratio < 0.18 or pair.trans_beats < 8:
        return ()
    rng = np.random.default_rng(int(seed) + 7919 * (candidate_index + 1))
    budget = min(3, max(1, int(np.floor(risk_ratio * 3.2))))
    if rng.random() > 0.25 + 0.65 * risk_ratio:
        budget -= 1
    if budget <= 0:
        return ()

    total = float(max(8.0, pair.trans_beats))
    anchors = [
        float(action.drums_swap_pos) * total,
        float(action.bass_swap_pos) * total,
        float(action.a_vocal_out_pos) * total,
    ]
    specs = [
        ("stutter", ("a_drums", "b_drums", "a_other")),
        ("silence_cut", ("a_drums", "b_drums", "a_other", "b_other")),
        ("reverse_throw", ("a_other", "a_vocals", "b_other")),
    ]
    order = list(rng.permutation(len(specs)))
    tools: list[CreativeTool] = []
    intervals: list[tuple[float, float]] = []
    for slot, spec_index in enumerate(order[:budget]):
        kind, targets = specs[int(spec_index)]
        duration = float(rng.choice((0.5, 1.0, 2.0, 4.0)))
        duration = min(duration, max(0.25, total * 0.18))
        anchor = anchors[(candidate_index + slot) % len(anchors)]
        start = float(np.clip(anchor + rng.normal(0.0, max(1.0, total * 0.045)), 0.0, total - duration))
        # Évite d'empiler des effets exactement au même endroit : on veut une
        # signature réellement distincte, pas une saturation accidentelle.
        if any(start < end + 0.5 and start + duration > begin - 0.5 for begin, end in intervals):
            start = float(np.clip(start + duration + 1.0, 0.0, total - duration))
        intervals.append((start, start + duration))
        intensity_floor = 0.28 + 0.30 * risk_ratio
        intensity = float(np.clip(rng.uniform(intensity_floor, 0.55 + 0.42 * risk_ratio), 0.2, 0.95))
        tools.append(
            CreativeTool(
                kind=kind,
                target=str(rng.choice(targets)),
                start_beat=start,
                duration_beats=duration,
                intensity=intensity,
            ).clamped(pair.trans_beats)
        )
    return tuple(tools)


def build_transition_mode_tools(
    pair: PairWindows,
    action: StemAction,
    mode: str,
) -> tuple[CreativeTool, ...]:
    """Construit des gestes audio distincts pour les archétypes du duel."""
    total = float(max(8.0, pair.trans_beats))
    drop = float(np.clip(action.drums_swap_pos, 0.25, 0.75)) * total
    vocal_out = float(np.clip(action.a_vocal_out_pos, 0.20, 0.90)) * total
    if mode in ("bass_swap", "drum_relay"):
        return ()
    if mode == "filter_echo_out":
        return (
            CreativeTool("reverse_throw", "a_vocals", max(0.0, vocal_out - 1.0), 1.0, 0.80),
        )
    if mode == "loop_riser":
        return (
            CreativeTool("silence_cut", "a_drums", max(0.0, drop - 0.5), 0.5, 0.82),
        )
    if mode in ("break_cut", "stutter_drop"):
        return (
            # Respiration courte avant l'impact, puis relais net des percussions.
            CreativeTool("silence_cut", "a_drums", max(0.0, drop - 0.5), 0.5, 0.86),
            CreativeTool("silence_cut", "a_other", drop, 0.75, 0.78),
            CreativeTool("reverse_throw", "a_vocals", max(0.0, vocal_out - 1.0), 1.0, 0.68),
        )
    if mode == "echo_freeze":
        return (
            CreativeTool("reverse_throw", "a_vocals", max(0.0, vocal_out - 1.0), 1.0, 0.82),
            CreativeTool("silence_cut", "a_other", vocal_out, 0.5, 0.72),
        )
    if mode == "rhythmic_gate":
        return (
            CreativeTool("silence_cut", "a_drums", max(0.0, drop - 0.75), 0.5, 0.78),
            CreativeTool("silence_cut", "a_other", drop, 0.5, 0.70),
            CreativeTool("reverse_throw", "a_vocals", max(0.0, vocal_out - 1.0), 1.0, 0.68),
        )
    return ()


def evaluate_candidate(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
    critic: TransitionCritic,
    taste_model: "BradleyTerryTasteModel | None" = None,
    harmony_score: float | None = None,
    tool_chain: Sequence[CreativeTool] = (),
    tension_cut_beats: float = 0.0,
    transition_mode: str = "relay_cut",
) -> CandidateResult:
    """Rend une action sur les stems et la note via l'Oreille interne + modèle de goût."""
    clamped = action.clamped()
    relay_cut = float(np.clip(tension_cut_beats, 0.0, 2.0))
    plan = build_stem_plan(
        pair,
        stems_a,
        stems_b,
        clamped,
        tension_cut_beats=relay_cut,
        harmony_score=harmony_score,
        transition_mode=transition_mode,
    )
    normalized_tools = tuple(tool.clamped(pair.trans_beats) for tool in tool_chain)
    mix = mix_stems(stems_a, stems_b, plan, tool_chain=normalized_tools)
    report = critic.score(
        mix,
        pair.sr,
        other_a=stems_a["other"],
        other_b=stems_b["other"],
        other_gains=(plan.gains_a["other"], plan.gains_b["other"]),
    )
    outcome = extract_outcome_features(plan, report, clamped, normalized_tools)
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

    # Un overlap mélodique élevé produit un mashup continu, même si les
    # métriques de rythme et de niveau restent bonnes. Le Critic ne voit pas
    # assez bien ce défaut sur des stems pleins : favoriser explicitement un
    # passage de relais, sans interdire les chevauchements créatifs modérés.
    melody_mash_penalty = 0.28 * float(
        np.clip((clamped.other_overlap - 0.45) / 0.55, 0.0, 1.0)
    )
    vocal_cross_penalty = 0.18 * float(
        np.clip((plan.a_vocal_out_beat - plan.b_vocal_in_beat) / 8.0, 0.0, 1.0)
    )

    total = (
        0.45 * report.overall
        + 0.35 * vocal_score
        + 0.20 * taste
        + _duel_reference_alignment(pair, clamped)
        - safety_penalty
        - melody_mash_penalty
        - vocal_cross_penalty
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
        tool_chain=normalized_tools,
        tension_cut_beats=relay_cut,
        transition_mode=transition_mode,
        transition_beats=float(pair.trans_beats),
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
    def _pad_outcome(features: list[float] | np.ndarray, target_dim: int = OUTCOME_FEATURE_DIM) -> np.ndarray:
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
            [0.0, 0.92, 0.92, 0.92, 1.0, 0.92, 0.5, 4.0, 0.5, 2.0, 0.625, 0.35, 0.60, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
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
            raw_rating = duel.get("rating")
            try:
                rating_weight = float(raw_rating) / 10.0 if raw_rating is not None else 0.5
            except (TypeError, ValueError):
                rating_weight = 0.5
            rating_weight = float(np.clip(0.35 + 1.30 * rating_weight, 0.35, 1.65))
            if winner == "neither":
                for bad_z in (za, zb):
                    diff = z_ref - bad_z
                    x_rows.extend((diff, -diff))
                    y_rows.extend((1, 0))
                    weights.extend((rating_weight, rating_weight))
                continue
            if winner == "tie":
                # Égalité : A et B ont une qualité proche, on attire les deux vers un équilibre neutre sans biais A/B.
                for good_z in (za, zb):
                    diff = good_z - z_ref
                    x_rows.extend((diff, -diff))
                    y_rows.extend((1, 0))
                    weights.extend((0.25 * rating_weight, 0.25 * rating_weight))
                continue
            diff = (za - zb) if winner == "a" else (zb - za)
            x_rows.extend((diff, -diff))
            y_rows.extend((1, 0))
            weights.extend((rating_weight, rating_weight))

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
    """Cerveau neural (inférence NumPy pure, entraînement PyTorch paresseux) prédisant `StemAction`."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: dict[str, np.ndarray] | None = None
        self.experience_count: int = 0

    @property
    def ready(self) -> bool:
        return self.weights is not None and self.experience_count >= MIN_EXPERIENCES_FOR_POLICY

    def fit(self, experiences: list[dict[str, Any]], *, epochs: int = 80) -> bool:
        self.experience_count = len(experiences)
        if len(experiences) < MIN_EXPERIENCES_FOR_POLICY:
            self.weights = None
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
        weights_np, mean, scale = train_policy_net(
            x,
            envelopes,
            lookahead,
            y,
            weights,
            epochs=epochs,
        )
        self.weights = weights_np
        self.mean = mean
        self.scale = scale
        return True

    def predict(
        self,
        pair_features: Sequence[float],
        envelopes: np.ndarray | None = None,
        lookahead: Sequence[float] | None = None,
    ) -> StemAction:
        if not self.ready or self.weights is None or self.mean is None or self.scale is None:
            return StemAction()
        return predict_action(
            self.weights,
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
            "state_dict": export_state_dict_json(self.weights) if self.weights is not None else None,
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
            model.weights = load_state_dict_json(data["state_dict"])
        return model

    def export_onnx(self, path: Path) -> Path:
        if self.weights is None:
            raise RuntimeError("Aucun réseau PyTorch prêt à exporter en ONNX")
        return export_policy_onnx(self.weights, path)


def transition_signature(
    pair: PairWindows,
    action: StemAction,
    tool_chain: Sequence[CreativeTool] = (),
    tension_cut_beats: float = 0.0,
    transition_mode: str = "relay_cut",
) -> str:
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
    tool_style = "+".join(
        f"{tool.kind}:{tool.target}:{round(tool.start_beat, 1)}:{round(tool.duration_beats, 1)}"
        for tool in tool_chain
    ) or "none"
    relay_style = f"relay{round(float(tension_cut_beats), 1)}" if tension_cut_beats >= 0.5 else "blend"
    return f"{dur_bucket}:{rhythm_lead}:{vocal_style}:{fx_style}:{relay_style}:{transition_mode}:tools={tool_style}"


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


@dataclass(frozen=True)
class _PlannedCandidate:
    idx: int
    action: StemAction
    transition_mode: str
    tool_chain: tuple[CreativeTool, ...]
    tension_cut_beats: float
    plan: StemPlan
    invariants_ok: bool
    structural_cost: float


def _adapt_action_for_archetype(
    pair: PairWindows,
    action: StemAction,
    archetype: str,
    candidate_index: int,
) -> tuple[StemAction, float]:
    """Pré-adapte l'action et la respiration de coupure aux invariants de l'archétype."""
    if archetype == "bass_swap":
        adapted = replace(
            action,
            loop_a_beats=0.0,
            other_overlap=min(action.other_overlap, 0.45),
            bass_swap_width=min(action.bass_swap_width, 2.0),
        ).clamped()
        return adapted, 0.0
    if archetype == "drum_relay":
        max_drums_width = 4.0 if pair.tempo_matched else 2.0
        adapted = replace(
            action,
            loop_a_beats=0.0,
            drums_swap_width=min(action.drums_swap_width, max_drums_width),
        ).clamped()
        return adapted, 0.0
    if archetype == "filter_echo_out":
        adapted = replace(
            action,
            loop_a_beats=0.0,
            a_hpf_sweep=max(action.a_hpf_sweep, 0.55),
            a_echo_throw=max(action.a_echo_throw, 0.55),
        ).clamped()
        return adapted, 0.0
    if archetype == "loop_riser":
        loop_beats = action.loop_a_beats if action.loop_a_beats >= 2.0 else (4.0 if pair.trans_beats >= 16 and candidate_index % 2 == 0 else 2.0)
        adapted = replace(
            action,
            loop_a_beats=loop_beats,
            b_lpf_intro=max(action.b_lpf_intro, 0.50),
            a_hpf_sweep=max(action.a_hpf_sweep, 0.45),
        ).clamped()
        return adapted, 0.0
    if archetype == "break_cut":
        adapted = replace(action, loop_a_beats=0.0).clamped()
        cut_beats = 1.0 if (candidate_index % 2 == 0 and pair.trans_beats >= 12) else 0.5
        return adapted, cut_beats
    return action.clamped(), 0.0


def _is_healthy_candidate(pair: PairWindows, cand: CandidateResult) -> bool:
    """Critère rapide de santé audio pour décider d'un repêchage éventuel."""
    return (
        cand.plan.vocal_overlap <= 0.05
        and cand.report.scores["headroom"] >= 0.7
        and cand.report.scores["bass"] >= 0.35
        and (not pair.tempo_matched or cand.report.scores["rhythm"] >= 0.55)
    )


def search_best_transition(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    critic: TransitionCritic,
    *,
    policy: StemPolicyModel | None = None,
    taste_model: BradleyTerryTasteModel | None = None,
    gesture_memory: DuelGestureMemory | None = None,
    n_candidates: int = 16,
    max_render: int = 6,
    seed: int = 42,
    originality: float = 0.0,
    risk: float = 0.0,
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
    total_beats = float(max(1, pair.trans_beats))
    preferred_drums = 0.50 * total_beats
    preferred_bass = 0.50 * total_beats
    if pair.tempo_matched and pair.trans_beats >= 16:
        preferred_drums = _choose_stem_handoff_beat(
            pair, stems_a["drums"], stems_b["drums"], preferred_drums
        )
        preferred_bass = _choose_stem_handoff_beat(
            pair, stems_a["bass"], stems_b["bass"], preferred_bass
        )
    drum_pos = preferred_drums / total_beats
    bass_pos = preferred_bass / total_beats
    other_rms_a = _stem_rms(stems_a["other"], pair.lead_n, pair.lead_n + pair.trans_n)
    other_rms_b = _stem_rms(stems_b["other"], pair.lead_n, pair.lead_n + pair.trans_n)
    other_balance = min(other_rms_a, other_rms_b) / max(other_rms_a, other_rms_b, 1e-6)
    harmony_hint = 0.50 if harmony_score is None else float(np.clip(harmony_score, 0.0, 1.0))
    audio_overlap = float(np.clip(0.25 + 0.45 * harmony_hint + 0.20 * other_balance, 0.25, 1.0))
    audio_anchor = StemAction(
        drums_swap_pos=drum_pos,
        drums_swap_width=float(np.clip(1.0 + 4.0 * _active_ratio(stems_b["drums"], pair.lead_n, pair.lead_n + pair.trans_n), 0.5, 6.0)),
        bass_swap_pos=bass_pos,
        bass_swap_width=float(np.clip(1.0 + 4.0 * _active_ratio(stems_b["bass"], pair.lead_n, pair.lead_n + pair.trans_n), 0.5, 6.0)),
        other_overlap=audio_overlap,
        a_vocal_out_pos=anchor_a_out,
        b_vocal_in_pos=anchor_b_in,
        vocal_ramp_beats=6.0 if pair.trans_beats >= 48 else 4.0,
    ).clamped()
    # Les candidats de départ proviennent de l'audio, de la policy apprise et
    # de l'ancre vocale. Les anciennes recettes « relais net », « vocal carry »
    # et « mashup long » sont supprimées : l'exploration doit pouvoir inventer
    # une combinaison qui n'existait pas dans le code.
    actions: list[StemAction] = [
        audio_anchor,
        StemAction.from_vector(anchor_vec),
        center,
    ]
    requested_candidates = max(1, int(n_candidates))
    render_cap = max(1, min(int(max_render), requested_candidates))
    pool_n = max(15, requested_candidates) if requested_candidates >= 8 else max(requested_candidates, 6)
    for idx in range(max(0, pool_n - len(actions))):
        if effective_originality > 0.0 and idx % 3 == 2:
            # Exploration créative : les deux relais restent indépendants et
            # peuvent volontairement s'éloigner si l'audio le justifie.
            sample = rng.uniform(low_bounds, high_bounds)
            sample[0] = float(np.clip(sample[0], 0.25, 0.75))
            sample[2] = float(np.clip(sample[2], 0.25, 0.75))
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
    actions = actions[:pool_n]

    creative_risk = max(
        float(np.clip(float(risk) / 100.0, 0.0, 1.0)),
        float(np.clip(effective_originality, 0.0, 1.0)),
    ) * 100.0
    mode_options = DISCRETE_ARCHETYPES if creative_risk >= 35.0 else SOBER_ARCHETYPES
    mode_order = [str(value) for value in rng.permutation(mode_options)]

    # Étape 1 (< 2 ms) : construire uniquement les StemPlan et pré-filtrer par invariants & coût structurel.
    planned_specs: list[_PlannedCandidate] = []
    for candidate_index, base_act in enumerate(actions):
        transition_mode = mode_order[candidate_index % len(mode_order)]
        act, relay_cut = _adapt_action_for_archetype(pair, base_act, transition_mode, candidate_index)
        tools = tuple(tool.clamped(pair.trans_beats) for tool in build_transition_mode_tools(pair, act, transition_mode))
        plan = build_stem_plan(
            pair,
            stems_a,
            stems_b,
            act,
            tension_cut_beats=relay_cut,
            harmony_score=harmony_score,
            transition_mode=transition_mode,
        )
        invariants_ok = passes_archetype_invariants(
            pair,
            act,
            plan,
            transition_mode,
            harmony_score=harmony_score,
            tension_cut_beats=relay_cut,
        )
        structural_cost = float(plan.vocal_overlap + 0.25 * plan.vocal_boundary_cost)
        planned_specs.append(
            _PlannedCandidate(
                idx=candidate_index,
                action=act,
                transition_mode=transition_mode,
                tool_chain=tools,
                tension_cut_beats=relay_cut,
                plan=plan,
                invariants_ok=invariants_ok,
                structural_cost=structural_cost,
            )
        )

    strict_valid = sorted(
        (spec for spec in planned_specs if spec.plan.vocal_overlap <= 0.02 and spec.invariants_ok),
        key=lambda spec: spec.structural_cost,
    )
    relaxed_valid = sorted(
        (spec for spec in planned_specs if spec.invariants_ok and spec.plan.vocal_overlap > 0.02),
        key=lambda spec: spec.structural_cost,
    )
    fallback_rest = sorted(
        (spec for spec in planned_specs if not spec.invariants_ok),
        key=lambda spec: spec.structural_cost,
    )
    ordered_pool = [*strict_valid, *relaxed_valid, *fallback_rest]

    target_count = (
        max(min(4, render_cap, len(strict_valid)), min(render_cap, len(strict_valid)))
        if len(strict_valid) >= 4
        else min(render_cap, len(ordered_pool))
    )
    selected_specs: list[_PlannedCandidate] = []
    selected_ids: set[int] = set()
    seen_modes: set[str] = set()

    # Couvrir d'abord un maximum d'archétypes distincts parmi les candidats stricts, puis le reste ordonné.
    for bucket in (strict_valid, ordered_pool):
        for spec in bucket:
            if len(selected_specs) >= target_count:
                break
            if spec.idx in selected_ids or spec.transition_mode in seen_modes:
                continue
            selected_specs.append(spec)
            selected_ids.add(spec.idx)
            seen_modes.add(spec.transition_mode)
    for bucket in (strict_valid, ordered_pool):
        for spec in bucket:
            if len(selected_specs) >= target_count:
                break
            if spec.idx in selected_ids:
                continue
            selected_specs.append(spec)
            selected_ids.add(spec.idx)

    reserve_plans = [spec for spec in ordered_pool if spec.idx not in selected_ids]

    # Étape 2 : rendu audio (mix_stems + Critic + Bradley-Terry) uniquement sur le Top diversifié.
    evaluated: list[CandidateResult] = []
    for spec in selected_specs:
        evaluated.append(
            evaluate_candidate(
                pair,
                stems_a,
                stems_b,
                spec.action,
                critic,
                taste_model,
                harmony_score=harmony_score,
                tool_chain=spec.tool_chain,
                tension_cut_beats=spec.tension_cut_beats,
                transition_mode=spec.transition_mode,
            )
        )
    healthy_count = sum(1 for item in evaluated if _is_healthy_candidate(pair, item))
    if healthy_count < 2 and reserve_plans and requested_candidates >= 8:
        for spec in reserve_plans[:2]:
            evaluated.append(
                evaluate_candidate(
                    pair,
                    stems_a,
                    stems_b,
                    spec.action,
                    critic,
                    taste_model,
                    harmony_score=harmony_score,
                    tool_chain=spec.tool_chain,
                    tension_cut_beats=spec.tension_cut_beats,
                    transition_mode=spec.transition_mode,
                )
            )
    def _intent_bonus(item: CandidateResult) -> float:
        # Bonus léger d'intention RIOT ; ne contourne jamais les pénalités du Critic.
        bonus = 0.0
        if intent == "breathe_contrast":
            breathing = item.action.b_vocal_in_pos - item.action.a_vocal_out_pos
            bonus += 0.025 if (breathing >= 0.18 or item.action.a_echo_throw >= 0.35) else 0.0
        elif intent == "build_peak":
            bonus += 0.020 if (item.action.a_hpf_sweep >= 0.35 or item.action.b_lpf_intro >= 0.35) else 0.0
        elif intent == "surprise_switch":
            bonus += 0.025 if (item.action.loop_a_beats >= 2.0 or item.action.a_echo_throw >= 0.35) else 0.0
        # Aucun archétype ne reçoit de bonus caché : le Critic, le modèle de
        # goût et les retours du DJ doivent départager les modes sur le rendu,
        # pas sur le nom de la recette.
        return bonus

    def _gesture_bonus(item: CandidateResult) -> float:
        # Le signal humain reste borné : le critic conserve la priorité sur la
        # sécurité audio et la cohérence rythmique.
        return 0.045 * gesture_memory.score(item) if gesture_memory is not None else 0.0

    history = list(recent_signatures or ())
    counts: dict[str, int] = {}
    for sig in history:
        counts[sig] = counts.get(sig, 0) + 1
    unblocked = [
        item for item in evaluated
        if counts.get(
            transition_signature(
                pair,
                item.action,
                item.tool_chain,
                item.tension_cut_beats,
                item.transition_mode,
            ),
            0,
        ) < max_repeats
    ]
    pool = unblocked if unblocked else evaluated
    pool.sort(
        key=lambda item: (
            item.total_score
            + _intent_bonus(item)
            + _gesture_bonus(item)
            + (
                0.035
                if history
                and counts.get(
                    transition_signature(
                        pair,
                        item.action,
                        item.tool_chain,
                        item.tension_cut_beats,
                        item.transition_mode,
                    ),
                    0,
                )
                == 0
                else 0.0
            )
        ),
        reverse=True,
    )
    if len(pool) >= 2:
        # Prioriser un challenger d'archétype distinct qui reste sain rythmiquement et sur la basse/niveau.
        challenger_idx = next(
            (
                i
                for i in range(1, len(pool))
                if pool[i].transition_mode != pool[0].transition_mode
                and pool[i].report.scores["rhythm"] >= 0.50
                and pool[i].report.scores["bass"] >= 0.65
                and pool[i].report.scores["loudness"] >= 0.65
            ),
            next(
                (
                    i
                    for i in range(1, len(pool))
                    if pool[i].transition_mode != pool[0].transition_mode
                    and pool[i].report.scores["rhythm"] >= 0.50
                ),
                next(
                    (i for i in range(1, len(pool)) if pool[i].transition_mode != pool[0].transition_mode),
                    None,
                ),
            ),
        )
        if challenger_idx is not None and challenger_idx != 1:
            challenger = pool.pop(challenger_idx)
            pool.insert(1, challenger)
    if len(pool) > render_cap:
        kept_indices: list[int] = [0]
        seen_modes_trim: set[str] = {pool[0].transition_mode}
        if len(pool) > 1:
            kept_indices.append(1)
            seen_modes_trim.add(pool[1].transition_mode)
        for idx in range(2, len(pool)):
            if len(kept_indices) >= render_cap:
                break
            mode_name = pool[idx].transition_mode
            if mode_name not in seen_modes_trim:
                kept_indices.append(idx)
                seen_modes_trim.add(mode_name)
        for idx in range(2, len(pool)):
            if len(kept_indices) >= render_cap:
                break
            if idx not in kept_indices:
                kept_indices.append(idx)
        kept_set = set(kept_indices)
        pool = [item for idx, item in enumerate(pool) if idx in kept_set]

    # Garder les buffers de pool[0] et pool[1] + celui du meilleur candidat passant tous les garde-fous Critic
    # au cas où pool[0] serait rejeté en aval par _try_render_stem_preview.
    keep_mix_indices: set[int] = {0, 1}
    guard_idx = next(
        (
            idx
            for idx, item in enumerate(pool)
            if item.report.scores["rhythm"] >= 0.65
            and item.report.scores["bass"] >= 0.65
            and item.report.scores["loudness"] >= 0.65
            and item.plan.vocal_overlap <= 0.02
        ),
        None,
    )
    if guard_idx is not None:
        keep_mix_indices.add(guard_idx)
    empty_mix = np.empty((2, 0), dtype=np.float32)
    pool = [
        item if idx in keep_mix_indices else replace(item, mix=empty_mix)
        for idx, item in enumerate(pool)
    ]
    return pool[0], pool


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
    rating: int | None = None,
    comment: str = "",
    transition_a: dict[str, Any] | None = None,
    transition_b: dict[str, Any] | None = None,
    archetype_a: str | None = None,
    archetype_b: str | None = None,
    reason_tags: Sequence[str] = (),
    duels_path: Path = DUELS_PATH,
    model_path: Path = TASTE_MODEL_PATH,
) -> BradleyTerryTasteModel:
    """Enregistre un duel ('a', 'b', 'tie', ou 'neither') et réentraîne le modèle de goût."""
    if winner not in ("a", "b", "tie", "neither"):
        raise ValueError(f"Gagnant invalide: {winner}")
    if len(features_a) != OUTCOME_FEATURE_DIM or len(features_b) != OUTCOME_FEATURE_DIM:
        raise ValueError(
            f"features_a et features_b doivent contenir exactement {OUTCOME_FEATURE_DIM} valeurs"
        )
    arr_a = np.asarray(features_a, dtype=np.float64)
    arr_b = np.asarray(features_b, dtype=np.float64)
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("features_a et features_b ne doivent contenir ni NaN ni Inf")
    normalized_tags: list[str] = []
    seen_tags: set[str] = set()
    for raw_tag in reason_tags:
        tag = str(raw_tag)
        if tag not in DUEL_REASON_TAGS:
            raise ValueError(f"Tag de retour duel invalide: {tag}")
        if tag not in seen_tags:
            seen_tags.add(tag)
            normalized_tags.append(tag)
    record: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "pair": pair_label,
        "features_a": features_a,
        "features_b": features_b,
        "winner": winner,
        "rating": int(rating) if rating is not None else None,
        "comment": comment[:4000],
    }
    if transition_a is not None:
        record["transition_a"] = transition_a
    if transition_b is not None:
        record["transition_b"] = transition_b
    if archetype_a is not None:
        record["archetype_a"] = str(archetype_a)
    if archetype_b is not None:
        record["archetype_b"] = str(archetype_b)
    if normalized_tags:
        record["reason_tags"] = normalized_tags
    append_jsonl(duels_path, record)
    model = BradleyTerryTasteModel()
    model.fit(load_jsonl(duels_path))
    model.save(model_path)
    return model


def archive_pre_archetypes_duels(
    *,
    duels_path: Path = DUELS_PATH,
    archive_path: Path | None = None,
    models_dir: Path | None = None,
) -> int:
    """Archive les duels et modèles pré-archétypes M2 afin de repartir sur une base propre."""
    target_archive = archive_path or duels_path.with_name("archive_v2_pre_archetypes.jsonl")
    target_dir = models_dir or duels_path.parent / "archive_v2_pre_archetypes"
    rows = load_jsonl(duels_path)
    legacy_rows = [
        row
        for row in rows
        if not (isinstance(row.get("archetype_a"), str) and row.get("archetype_a"))
        and not (isinstance(row.get("archetype_b"), str) and row.get("archetype_b"))
    ]
    kept_rows = [
        row
        for row in rows
        if (isinstance(row.get("archetype_a"), str) and row.get("archetype_a"))
        or (isinstance(row.get("archetype_b"), str) and row.get("archetype_b"))
    ]
    if legacy_rows:
        target_archive.parent.mkdir(parents=True, exist_ok=True)
        existing_ids = {str(item.get("id", "")) for item in load_jsonl(target_archive)}
        with target_archive.open("a", encoding="utf-8") as handle:
            for row in legacy_rows:
                row_id = str(row.get("id", ""))
                if row_id and row_id in existing_ids:
                    continue
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if kept_rows:
            duels_path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in kept_rows) + "\n",
                encoding="utf-8",
            )
        else:
            duels_path.unlink(missing_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        for artifact_name in ("taste_model.json", "stem_policy.json", "self_play_experiences.jsonl"):
            src = duels_path.parent / artifact_name
            if src.is_file():
                dst = target_dir / artifact_name
                if not dst.exists():
                    shutil.move(str(src), str(dst))
    return len(legacy_rows)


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
        "creative_tools": [tool.to_json() for tool in best.tool_chain],
        "tension_cut_beats": round(best.tension_cut_beats, 4),
        "transition_mode": best.transition_mode,
        "transition_beats": round(best.transition_beats, 4),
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
