"""Transition « consciente des stems » : MixWeaver-lite, sans apprentissage.

Au lieu d'un fondu stéréo unique, chaque stem (drums / bass / other / vocals) de A et
de B reçoit sa propre automation. Le gabarit rythmique est fixe (passage de relais de
la section rythmique à la mi-transition, mélodie qui se chevauche longuement) ; seul le
placement des voix est optimisé par recherche discrète pour minimiser le chevauchement
voix-sur-voix, le défaut le plus audible d'un mix stéréo de deux titres chantés.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stems import STEM_NAMES
from .transition_lab import PairWindows, finalize, ramp

ENVELOPE_HOP_SEC = 0.25
VOCAL_RAMP_BEATS = 4.0
GRID_STEP_BEATS = 2


@dataclass(frozen=True)
class StemAction:
    """Vecteur d'action continu et borné pilotant une transition par stems."""

    drums_swap_pos: float = 0.50
    drums_swap_width: float = 4.0
    bass_swap_pos: float = 0.50
    bass_swap_width: float = 2.0
    other_overlap: float = 0.625
    a_vocal_out_pos: float = 0.625
    b_vocal_in_pos: float = 0.375
    vocal_ramp_beats: float = VOCAL_RAMP_BEATS

    def clamped(self) -> "StemAction":
        return StemAction(
            drums_swap_pos=float(np.clip(self.drums_swap_pos, 0.25, 0.75)),
            drums_swap_width=float(np.clip(self.drums_swap_width, 4.0, 8.0)),
            bass_swap_pos=float(np.clip(self.bass_swap_pos, 0.25, 0.75)),
            bass_swap_width=float(np.clip(self.bass_swap_width, 2.0, 6.0)),
            other_overlap=float(np.clip(self.other_overlap, 0.25, 1.0)),
            a_vocal_out_pos=float(np.clip(self.a_vocal_out_pos, 0.125, 1.0)),
            b_vocal_in_pos=float(np.clip(self.b_vocal_in_pos, 0.0, 0.875)),
            vocal_ramp_beats=float(np.clip(self.vocal_ramp_beats, 2.0, 10.0)),
        )

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.drums_swap_pos,
                self.drums_swap_width,
                self.bass_swap_pos,
                self.bass_swap_width,
                self.other_overlap,
                self.a_vocal_out_pos,
                self.b_vocal_in_pos,
                self.vocal_ramp_beats,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def from_vector(values: np.ndarray | list[float]) -> "StemAction":
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size != 8:
            raise ValueError(f"StemAction attend 8 valeurs, reçu {arr.size}")
        return StemAction(*[float(v) for v in arr]).clamped()


@dataclass(frozen=True)
class StemPlan:
    gains_a: dict[str, np.ndarray]
    gains_b: dict[str, np.ndarray]
    a_vocal_out_beat: float
    b_vocal_in_beat: float
    vocal_overlap: float
    vocal_boundary_cost: float = 0.0


def _beats_to_ramp(pair: PairWindows, start_beat: float, end_beat: float) -> np.ndarray:
    origin = pair.lead_n
    return ramp(pair.total_n, origin + pair.beat(start_beat), origin + pair.beat(end_beat))


def _frame_envelope(stem_timeline: np.ndarray, hop: int) -> np.ndarray:
    mono = np.mean(stem_timeline, axis=0).astype(np.float64)
    frames = mono.size // hop
    rms = np.sqrt(np.mean(mono[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    scale = float(np.percentile(rms, 95))
    return np.clip(rms / scale, 0.0, 1.0) if scale > 1e-6 else np.zeros_like(rms)


def vocal_overlap(
    pair: PairWindows,
    vocals_a_timeline: np.ndarray,
    vocals_b_timeline: np.ndarray,
    gain_a: np.ndarray,
    gain_b: np.ndarray,
) -> float:
    """Part (0..1) de la fenêtre où une voix de A et une voix de B s'entendent ensemble."""
    hop = max(1, int(ENVELOPE_HOP_SEC * pair.sr))
    env_a = _frame_envelope(vocals_a_timeline, hop)
    env_b = _frame_envelope(vocals_b_timeline, hop)
    frames = min(env_a.size, env_b.size)
    centres = np.arange(frames) * hop + hop // 2
    a = env_a[:frames] * gain_a[centres]
    b = env_b[:frames] * gain_b[centres]
    region = slice(pair.lead_n // hop, (pair.lead_n + pair.trans_n) // hop)
    return float(np.mean(a[region] * b[region]))


def vocal_boundary_cost(
    pair: PairWindows,
    vocals_a_timeline: np.ndarray,
    vocals_b_timeline: np.ndarray,
    a_out_beat: float,
    b_in_beat: float,
    ramp_beats: float,
) -> float:
    """Pénalise les coupes vocales en pleine phrase de A, les entrées en plein mot de B et les trous excessifs."""
    hop = max(1, int(ENVELOPE_HOP_SEC * pair.sr))
    env_a = _frame_envelope(vocals_a_timeline, hop)
    env_b = _frame_envelope(vocals_b_timeline, hop)
    frames = min(env_a.size, env_b.size)
    if frames < 4:
        return 0.0

    def _beat_slice(b_start: float, b_end: float) -> slice:
        i0 = max(0, min(frames - 1, (pair.lead_n + pair.beat(b_start)) // hop))
        i1 = max(i0 + 1, min(frames, (pair.lead_n + pair.beat(b_end)) // hop))
        return slice(i0, i1)

    total_beats = float(pair.trans_beats)
    # 1. Coupe en pleine phrase de A : mesure l'énergie vocale juste avant a_out si A chante encore après.
    before_a = float(np.mean(env_a[_beat_slice(max(0.0, a_out_beat - 1.5), a_out_beat)]))
    after_a = (
        float(np.mean(env_a[_beat_slice(a_out_beat, min(total_beats, a_out_beat + 2.0))]))
        if a_out_beat < total_beats - 1.0
        else 0.0
    )
    cut_a = max(0.0, min(before_a, after_a) - 0.18) if a_out_beat < total_beats - 1.5 else 0.0

    # 2. Entrée en plein mot de B : B chantait déjà fort juste avant b_in alors qu'on le démasque tard.
    pre_b = (
        float(np.mean(env_b[_beat_slice(max(0.0, b_in_beat - 2.0), b_in_beat)]))
        if b_in_beat > 1.5
        else 0.0
    )
    entry_b = max(0.0, pre_b - 0.22)

    # 3. Amputation prématurée de A : pénalise si on coupe A alors qu'il chante encore sur le reste.
    rem_a = (
        float(np.mean(env_a[_beat_slice(a_out_beat, total_beats)]))
        if a_out_beat < total_beats - 1.5
        else 0.0
    )
    lost_a = max(0.0, rem_a - 0.12)

    # 4. Respiration instrumentale (duel_2 / duel_33) : sur transition longue (>= 12 mesures),
    # un tapis instrumental sans voix entre 20 % et 55 % est souhaitable ; ne pénaliser que l'excès.
    gap_beats = max(0.0, b_in_beat - a_out_beat)
    max_free_gap = max(6.0, 0.60 * total_beats) if total_beats >= 48.0 else 6.0
    b_ready = (
        float(np.mean(env_b[_beat_slice(min(total_beats - 2.0, a_out_beat + 2.0), min(total_beats, b_in_beat + 1.0))]))
        if gap_beats > max_free_gap
        else 0.0
    )
    gap_cost = 0.015 * max(0.0, gap_beats - max_free_gap) * min(1.0, b_ready * 2.0)

    # 5. Rampe vocale trop sèche sur une transition longue (>= 10 mesures).
    ramp_cost = 0.12 * max(0.0, 5.5 - ramp_beats) if total_beats >= 40.0 else 0.0

    return float(np.clip(0.9 * cut_a + 0.9 * entry_b + 0.45 * lost_a + gap_cost + ramp_cost, 0.0, 1.5))


def build_stem_plan(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
    *,
    tension_cut_beats: float = 0.0,
    harmony_score: float | None = None,
) -> StemPlan:
    """Construit un `StemPlan` complet à partir d'un `StemAction` borné."""
    act = action.clamped()
    total_beats = float(pair.trans_beats)
    if not pair.tempo_matched:
        # Tempos incompatibles (> 12 % d'écart) : relais séquentiel Open-Format sans superposition rythmique.
        cut_end = 0.48 * total_beats
        entry_start = 0.50 * total_beats
        drums_a = 1.0 - _beats_to_ramp(pair, max(0.0, cut_end - 1.5), cut_end)
        bass_a = 1.0 - _beats_to_ramp(pair, max(0.0, cut_end - 1.5), cut_end)
        swap_in = _beats_to_ramp(pair, entry_start, min(total_beats, entry_start + 1.0))
        swap_bass = _beats_to_ramp(pair, entry_start, min(total_beats, entry_start + 1.0))
        other_out = _beats_to_ramp(pair, 0.25 * total_beats, 0.58 * total_beats)
        other_in = _beats_to_ramp(pair, 0.42 * total_beats, 0.72 * total_beats)
        a_out = 0.42 * total_beats
        b_in = 0.52 * total_beats
        gain_voc_a = 1.0 - _beats_to_ramp(pair, max(0.0, a_out - 2.0), a_out)
        gain_voc_b = _beats_to_ramp(pair, b_in, min(total_beats, b_in + 2.0))
        overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_voc_a, gain_voc_b)
        boundary_cost = vocal_boundary_cost(
            pair, stems_a["vocals"], stems_b["vocals"], a_out, b_in, 2.0
        )
        return StemPlan(
            gains_a={
                "drums": drums_a,
                "bass": bass_a,
                "other": np.sqrt(1.0 - other_out),
                "vocals": gain_voc_a,
            },
            gains_b={
                "drums": swap_in,
                "bass": swap_bass,
                "other": np.sqrt(other_in),
                "vocals": gain_voc_b,
            },
            a_vocal_out_beat=a_out,
            b_vocal_in_beat=b_in,
            vocal_overlap=overlap,
            vocal_boundary_cost=boundary_cost,
        )

    drums_mid = act.drums_swap_pos * total_beats
    bass_mid = act.bass_swap_pos * total_beats
    drums_width = act.drums_swap_width
    bass_width = act.bass_swap_width
    if total_beats >= 64.0:
        # Transitions longues (>= 16 mesures) : caler les relais sur des frontières de 1 ou 2 mesures.
        phrase_step = 8.0 if total_beats >= 80.0 else 4.0
        drums_mid = float(np.clip(round(drums_mid / phrase_step) * phrase_step, 4.0, total_beats - 4.0))
        bass_mid = float(np.clip(round(bass_mid / 4.0) * 4.0, 4.0, total_beats - 4.0))
        drums_width = max(drums_width, 4.0)
        if total_beats >= 80.0:
            bass_width = max(bass_width, 4.0)
    if tension_cut_beats > 0.0 and total_beats >= 12.0:
        cut = float(np.clip(tension_cut_beats, 0.5, 2.0))
        drop_beat = float(np.clip(round(drums_mid / 4.0) * 4.0, 4.0, total_beats - 4.0))
        cut_start = max(0.0, drop_beat - cut)
        fade_out_end = min(drop_beat, cut_start + 0.15)
        swap_in = _beats_to_ramp(pair, max(0.0, drop_beat - 0.15), min(total_beats, drop_beat + 0.15))
        a_cut_down = 1.0 - _beats_to_ramp(pair, cut_start, fade_out_end)
        drums_a = a_cut_down
        bass_a = a_cut_down if abs(bass_mid - drop_beat) <= 6.0 else (1.0 - _beats_to_ramp(
            pair,
            max(0.0, bass_mid - bass_width * 0.5),
            min(total_beats, bass_mid + bass_width * 0.5),
        ))
        swap_bass = swap_in if abs(bass_mid - drop_beat) <= 6.0 else _beats_to_ramp(
            pair,
            max(0.0, bass_mid - bass_width * 0.5),
            min(total_beats, bass_mid + bass_width * 0.5),
        )
    else:
        swap_in = _beats_to_ramp(
            pair,
            max(0.0, drums_mid - drums_width * 0.5),
            min(total_beats, drums_mid + drums_width * 0.5),
        )
        swap_bass = _beats_to_ramp(
            pair,
            max(0.0, bass_mid - bass_width * 0.5),
            min(total_beats, bass_mid + bass_width * 0.5),
        )
        drums_a = 1.0 - swap_in
        bass_a = 1.0 - swap_bass

    if harmony_score is not None and harmony_score < 0.65:
        # En cas d'écart harmonique, éviter que les deux mélodies (`other`) jouent ensemble.
        mid = 0.50 * total_beats
        other_in = _beats_to_ramp(pair, max(0.0, mid - 1.0), min(total_beats, 0.85 * total_beats))
        other_out = _beats_to_ramp(pair, 0.15 * total_beats, min(total_beats, mid + 1.0))
    else:
        other_in_end = total_beats * (0.25 + 0.50 * act.other_overlap)
        other_out_start = total_beats * (0.50 - 0.35 * act.other_overlap)
        other_in = _beats_to_ramp(pair, 0.0, other_in_end)
        other_out = _beats_to_ramp(pair, max(0.0, other_out_start), total_beats)

    a_out = act.a_vocal_out_pos * total_beats
    b_in = act.b_vocal_in_pos * total_beats
    gain_voc_a = 1.0 - _beats_to_ramp(pair, max(0.0, a_out - act.vocal_ramp_beats), a_out)
    gain_voc_b = _beats_to_ramp(pair, b_in, min(total_beats, b_in + act.vocal_ramp_beats))
    overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_voc_a, gain_voc_b)
    boundary_cost = vocal_boundary_cost(
        pair, stems_a["vocals"], stems_b["vocals"], a_out, b_in, act.vocal_ramp_beats
    )

    return StemPlan(
        gains_a={
            "drums": drums_a,
            "bass": bass_a,
            "other": np.sqrt(1.0 - other_out),
            "vocals": gain_voc_a,
        },
        gains_b={
            "drums": swap_in,
            "bass": swap_bass,
            "other": np.sqrt(other_in),
            "vocals": gain_voc_b,
        },
        a_vocal_out_beat=a_out,
        b_vocal_in_beat=b_in,
        vocal_overlap=overlap,
        vocal_boundary_cost=boundary_cost,
    )


def plan_stem_transition(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> StemPlan:
    """Gabarit rythmique fixe + placement optimisé des voix. `stems_*` déjà sur la ligne de temps."""
    best: tuple[float, float, float] | None = None
    step = 4 if pair.trans_beats >= 64 else GRID_STEP_BEATS
    ramp_beats = 6.0 if pair.trans_beats >= 48 else VOCAL_RAMP_BEATS
    positions = range(0, int(pair.trans_beats) + 1, step)
    for a_out in positions:
        gain_a = 1.0 - _beats_to_ramp(pair, a_out - ramp_beats, a_out)
        for b_in in positions:
            gain_b = _beats_to_ramp(pair, b_in, b_in + ramp_beats)
            overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_a, gain_b)
            boundary = vocal_boundary_cost(
                pair, stems_a["vocals"], stems_b["vocals"], float(a_out), float(b_in), ramp_beats
            )
            a_frac = a_out / float(pair.trans_beats)
            b_frac = b_in / float(pair.trans_beats)
            if pair.trans_beats >= 48:
                # Préférence issue de duel_2/duel_33 : voix A coupée tôt, tapis instrumental, voix B posée.
                breathing = b_frac - a_frac
                breath_bonus = 0.04 if (a_frac <= 0.38 and b_frac >= 0.56 and breathing >= 0.22) else 0.0
                cost = overlap + 0.25 * boundary - breath_bonus
            else:
                # Départage : garder la voix de A le plus tard possible, faire entrer celle de B tôt.
                cost = (
                    overlap
                    + 0.25 * boundary
                    - 0.02 * a_frac
                    - 0.02 * (1.0 - b_frac)
                )
            if best is None or cost < best[0]:
                best = (cost, float(a_out), float(b_in))
    assert best is not None
    _, a_out, b_in = best
    action = StemAction(
        a_vocal_out_pos=a_out / float(pair.trans_beats),
        b_vocal_in_pos=b_in / float(pair.trans_beats),
        vocal_ramp_beats=ramp_beats,
    )
    return build_stem_plan(pair, stems_a, stems_b, action)


def mix_stems(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    plan: StemPlan,
) -> np.ndarray:
    mix = np.zeros_like(stems_a[STEM_NAMES[0]])
    for name in STEM_NAMES:
        mix += stems_a[name] * plan.gains_a[name] + stems_b[name] * plan.gains_b[name]
    return finalize(mix)


def baseline_vocal_overlap(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> float:
    """Chevauchement vocal du fondu stéréo classique (mêmes stems, mêmes enveloppes)."""
    fade = _beats_to_ramp(pair, 0.0, pair.trans_beats)
    return vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], np.sqrt(1.0 - fade), np.sqrt(fade))
