"""Transition « consciente des stems » : MixWeaver-lite, sans apprentissage.

Au lieu d'un fondu stéréo unique, chaque stem (drums / bass / other / vocals) de A et
de B reçoit sa propre automation. Le gabarit rythmique est fixe (passage de relais de
la section rythmique à la mi-transition, mélodie qui se chevauche longuement) ; seul le
placement des voix est optimisé par recherche discrète pour minimiser le chevauchement
voix-sur-voix, le défaut le plus audible d'un mix stéréo de deux titres chantés.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from .stems import STEM_NAMES
from .transition_lab import PairWindows, finalize, ramp

ENVELOPE_HOP_SEC = 0.25
VOCAL_RAMP_BEATS = 4.0
GRID_STEP_BEATS = 2
CROSSOVER_HZ = 140.0
SOBER_ARCHETYPES = ("bass_swap", "drum_relay", "filter_echo_out")
CREATIVE_ARCHETYPES = ("loop_riser", "break_cut")
DISCRETE_ARCHETYPES = SOBER_ARCHETYPES + CREATIVE_ARCHETYPES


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
    a_hpf_sweep: float = 0.0
    a_echo_throw: float = 0.0
    b_lpf_intro: float = 0.0
    loop_a_beats: float = 0.0

    def clamped(self) -> "StemAction":
        raw_loop = float(self.loop_a_beats)
        if raw_loop >= 3.0:
            snapped_loop = 4.0
        elif raw_loop >= 1.0:
            snapped_loop = 2.0
        else:
            snapped_loop = 0.0
        return StemAction(
            drums_swap_pos=float(np.clip(self.drums_swap_pos, 0.25, 0.75)),
            drums_swap_width=float(np.clip(self.drums_swap_width, 0.5, 8.0)),
            bass_swap_pos=float(np.clip(self.bass_swap_pos, 0.25, 0.75)),
            bass_swap_width=float(np.clip(self.bass_swap_width, 0.5, 6.0)),
            other_overlap=float(np.clip(self.other_overlap, 0.25, 1.0)),
            a_vocal_out_pos=float(np.clip(self.a_vocal_out_pos, 0.125, 1.0)),
            b_vocal_in_pos=float(np.clip(self.b_vocal_in_pos, 0.0, 0.875)),
            vocal_ramp_beats=float(np.clip(self.vocal_ramp_beats, 2.0, 10.0)),
            a_hpf_sweep=float(np.clip(self.a_hpf_sweep, 0.0, 1.0)),
            a_echo_throw=float(np.clip(self.a_echo_throw, 0.0, 1.0)),
            b_lpf_intro=float(np.clip(self.b_lpf_intro, 0.0, 1.0)),
            loop_a_beats=snapped_loop,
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

    def to_full_vector(self) -> np.ndarray:
        return np.asarray(
            [
                *self.to_vector().tolist(),
                self.a_hpf_sweep,
                self.a_echo_throw,
                self.b_lpf_intro,
                self.loop_a_beats,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def from_vector(values: np.ndarray | list[float]) -> "StemAction":
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size not in (8, 12):
            raise ValueError(f"StemAction attend 8 ou 12 valeurs, reçu {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("StemAction refuse les valeurs NaN ou infinies")
        return StemAction(*[float(v) for v in arr]).clamped()


@dataclass(frozen=True)
class CreativeTool:
    """Effet créatif discret, séparé du vecteur appris des `StemAction`.

    Les outils sont exprimés en temps musical relatif au début de la transition.
    Ils sont toujours re-bornés avant rendu afin qu'une proposition IA invalide ne
    puisse ni indexer hors du buffer ni créer une amplitude non finie.
    """

    kind: str
    target: str
    start_beat: float
    duration_beats: float
    intensity: float

    _KINDS = frozenset(("stutter", "silence_cut", "reverse_throw"))
    _TARGETS = frozenset(("a_drums", "a_other", "a_vocals", "b_drums", "b_other", "b_vocals"))

    def clamped(self, trans_beats: float) -> "CreativeTool":
        total = max(1.0, float(trans_beats))
        kind = self.kind if self.kind in self._KINDS else "stutter"
        target = self.target if self.target in self._TARGETS else "a_other"
        duration = float(np.clip(self.duration_beats, 0.25, min(8.0, total)))
        start = float(np.clip(self.start_beat, 0.0, max(0.0, total - duration)))
        intensity = float(np.clip(self.intensity, 0.0, 1.0))
        return CreativeTool(kind, target, start, duration, intensity)

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "startBeat": round(float(self.start_beat), 4),
            "durationBeats": round(float(self.duration_beats), 4),
            "intensity": round(float(self.intensity), 4),
        }

    @staticmethod
    def from_json(value: Any, trans_beats: float) -> "CreativeTool":
        if not isinstance(value, dict):
            raise ValueError("CreativeTool doit être un objet")
        try:
            tool = CreativeTool(
                kind=str(value.get("kind", "stutter")),
                target=str(value.get("target", "a_other")),
                start_beat=float(value.get("startBeat", 0.0)),
                duration_beats=float(value.get("durationBeats", 1.0)),
                intensity=float(value.get("intensity", 0.0)),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("CreativeTool contient une valeur invalide") from error
        if not np.all(np.isfinite([tool.start_beat, tool.duration_beats, tool.intensity])):
            raise ValueError("CreativeTool refuse les valeurs NaN ou infinies")
        return tool.clamped(trans_beats)


@dataclass(frozen=True)
class StemPlan:
    gains_a: dict[str, np.ndarray]
    gains_b: dict[str, np.ndarray]
    a_vocal_out_beat: float
    b_vocal_in_beat: float
    vocal_overlap: float
    vocal_boundary_cost: float = 0.0
    a_hpf_sweep: float = 0.0
    a_echo_throw: float = 0.0
    b_lpf_intro: float = 0.0
    loop_a_beats: float = 0.0
    sr: int = 44100
    period_a: float = 0.5
    lead_n: int = 0
    trans_n: int = 0
    archetype: str = "blend"


def _lr4_split(
    signal: np.ndarray,
    sr: int,
    cutoff_hz: float = CROSSOVER_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Sépare un signal stéréo en deux bandes Linkwitz-Riley 4e ordre (`low + high == signal`)."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.shape[1] == 0:
        return arr.copy(), np.zeros_like(arr)
    safe_fc = float(np.clip(cutoff_hz, 20.0, 0.45 * sr))
    sos = butter(2, safe_fc, btype="low", fs=sr, output="sos")
    if arr.shape[1] > 24:
        low = sosfiltfilt(sos, arr, axis=-1).astype(np.float32)
    else:
        low = sosfilt(np.vstack([sos, sos]), arr, axis=-1).astype(np.float32)
    high = (arr - low).astype(np.float32)
    return low, high


def _robust_stem_rms(signal: np.ndarray, start: int, end: int) -> float:
    """Mesure l'énergie active d'un stem sans laisser les silences biaiser le gain."""
    segment = np.asarray(signal[:, max(0, start) : min(signal.shape[1], end)], dtype=np.float64)
    if segment.shape[1] < 32:
        return 0.0
    mono = np.sqrt(np.mean(segment * segment, axis=0))
    hop = max(32, min(4096, mono.size // 24))
    frames = mono.size // hop
    if frames < 2:
        return float(np.sqrt(np.mean(mono * mono)))
    rms = np.sqrt(np.mean(mono[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    active_floor = float(np.percentile(rms, 25))
    active = rms[rms >= max(1e-6, active_floor)]
    return float(np.percentile(active, 60)) if active.size else 0.0


def calibrate_stem_levels(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    pair: PairWindows,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Aligne A/B par stem avant les automations de transition.

    Demucs sépare correctement les familles mais ne promet pas que le RMS de
    `drums` ou `other` sera identique d'un morceau à l'autre. Sans cette étape,
    une rampe mathématiquement correcte peut rester musicalement déséquilibrée.
    Les corrections sont symétriques, bornées et ne touchent pas les buffers
    d'origine.
    """
    start = int(pair.lead_n)
    end = int(pair.lead_n + pair.trans_n)
    calibrated_a: dict[str, np.ndarray] = {}
    calibrated_b: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        source_a = np.asarray(stems_a[name], dtype=np.float32)
        source_b = np.asarray(stems_b[name], dtype=np.float32)
        rms_a = _robust_stem_rms(source_a, start, end)
        rms_b = _robust_stem_rms(source_b, start, end)
        gain_a = 1.0
        gain_b = 1.0
        if rms_a > 1e-5 and rms_b > 1e-5:
            target = float(np.sqrt(rms_a * rms_b))
            gain_a = float(np.clip(target / rms_a, 0.55, 1.65))
            gain_b = float(np.clip(target / rms_b, 0.55, 1.65))
        calibrated_a[name] = np.ascontiguousarray(source_a * np.float32(gain_a))
        calibrated_b[name] = np.ascontiguousarray(source_b * np.float32(gain_b))
    return calibrated_a, calibrated_b


def _beats_to_ramp(pair: PairWindows, start_beat: float, end_beat: float) -> np.ndarray:
    origin = pair.lead_n
    return ramp(pair.total_n, origin + pair.beat(start_beat), origin + pair.beat(end_beat))


def _window_rms(signal: np.ndarray, start: int, end: int) -> float:
    """RMS robuste d'une fenêtre stéréo, bornée à la ligne de temps."""
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        return 0.0
    lo = max(0, min(array.shape[1], int(start)))
    hi = max(lo, min(array.shape[1], int(end)))
    if hi - lo < 32:
        return 0.0
    values = array[:, lo:hi]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(finite * finite)))


def _choose_stem_handoff_beat(
    pair: PairWindows,
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    preferred_beat: float,
) -> float:
    """Choisit un relais musical à partir de l'énergie réelle des deux stems.

    L'action de l'IA fournit une intention, pas une position aveugle. On garde
    cette intention comme repli et comme ancre de stabilité, puis on ne la
    déplace que si une frontière de mesure offre réellement une meilleure
    sortie de A et une meilleure entrée de B. Cela évite de faire suivre à la
    batterie les variations aléatoires d'une enveloppe locale ou le bruit de
    séparation des stems.
    """
    total_beats = float(pair.trans_beats)
    if total_beats < 16.0:
        return float(np.clip(preferred_beat, 4.0, max(4.0, total_beats - 4.0)))

    grid = 4.0
    grid_min = 4.0
    grid_max = max(grid_min, total_beats - grid)
    fallback = float(np.clip(round(preferred_beat / grid) * grid, grid_min, grid_max))
    origin = pair.lead_n
    end = origin + pair.trans_n
    scale_a = _robust_stem_rms(stem_a, origin, end)
    scale_b = _robust_stem_rms(stem_b, origin, end)
    if scale_a <= 1e-6 or scale_b <= 1e-6:
        return fallback

    def normalized_window(stem: np.ndarray, start_beat: float, end_beat: float, scale: float) -> float:
        value = _window_rms(
            stem,
            origin + pair.beat(max(0.0, start_beat)),
            origin + pair.beat(min(total_beats, end_beat)),
        )
        return float(np.clip(value / scale, 0.0, 1.5))

    candidates = np.arange(grid_min, grid_max + 0.1, grid, dtype=np.float64)
    scores: list[float] = []
    for candidate in candidates:
        # A doit encore porter la fin de sa phrase ; B doit déjà avoir une
        # section exploitable juste après le relais.
        a_before = normalized_window(stem_a, candidate - 4.0, candidate, scale_a)
        b_after = normalized_window(stem_b, candidate, candidate + 4.0, scale_b)
        a_overlap = normalized_window(stem_a, candidate - 1.0, candidate + 2.0, scale_a)
        b_overlap = normalized_window(stem_b, candidate - 1.0, candidate + 2.0, scale_b)

        presence = min(1.0, a_before) * min(1.0, b_after)
        balance = 1.0 - min(1.0, abs(a_before - b_after) / max(0.25, a_before + b_after))
        # Un léger chevauchement est utile, mais deux basses/drums pleins au
        # même instant créent le grondement que l'audition précédente a relevé.
        collision = min(1.0, a_overlap) * min(1.0, b_overlap)
        distance = min(1.0, abs(float(candidate) - fallback) / max(4.0, total_beats * 0.5))
        scores.append(float(0.56 * presence + 0.28 * balance - 0.16 * collision - 0.04 * distance))

    preferred_index = int(np.argmin(np.abs(candidates - fallback)))
    best_index = int(np.argmax(scores))
    # Hystérésis : ne pas déplacer un relais pour un gain insignifiant dû à un
    # micro-écart de RMS entre deux mesures.
    if scores[best_index] < scores[preferred_index] + 0.08:
        return fallback
    return float(candidates[best_index])


def _frame_envelope(stem_timeline: np.ndarray, hop: int) -> np.ndarray:
    mono = np.mean(stem_timeline, axis=0).astype(np.float64)
    frames = mono.size // hop
    rms = np.sqrt(np.mean(mono[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    scale = float(np.percentile(rms, 95))
    return np.clip(rms / scale, 0.0, 1.0) if scale > 1e-6 else np.zeros_like(rms)


def _vocal_overlap_from_env(
    pair: PairWindows,
    env_a: np.ndarray,
    env_b: np.ndarray,
    gain_a: np.ndarray,
    gain_b: np.ndarray,
    hop: int,
) -> float:
    """Calcule la part (0..1) de chevauchement vocal depuis des enveloppes précalculées."""
    frames = min(env_a.size, env_b.size)
    centres = np.arange(frames) * hop + hop // 2
    a = env_a[:frames] * gain_a[centres]
    b = env_b[:frames] * gain_b[centres]
    region = slice(pair.lead_n // hop, (pair.lead_n + pair.trans_n) // hop)
    return float(np.mean(a[region] * b[region]))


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
    return _vocal_overlap_from_env(pair, env_a, env_b, gain_a, gain_b, hop)


def _vocal_boundary_cost_from_env(
    pair: PairWindows,
    env_a: np.ndarray,
    env_b: np.ndarray,
    a_out_beat: float,
    b_in_beat: float,
    ramp_beats: float,
    hop: int,
) -> float:
    """Calcule le coût de coupure/entrée vocale depuis des enveloppes précalculées."""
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
    return _vocal_boundary_cost_from_env(
        pair, env_a, env_b, a_out_beat, b_in_beat, ramp_beats, hop
    )


def build_stem_plan(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
    *,
    tension_cut_beats: float = 0.0,
    harmony_score: float | None = None,
    transition_mode: str = "blend",
) -> StemPlan:
    """Construit un `StemPlan` complet à partir d'un `StemAction` borné."""
    act = action.clamped()
    total_beats = float(pair.trans_beats)
    is_discrete = transition_mode in DISCRETE_ARCHETYPES
    drums_mid = act.drums_swap_pos * total_beats
    bass_mid = act.bass_swap_pos * total_beats
    if not pair.tempo_matched:
        # Tempos incompatibles : respecte l'action de l'IA et les 4 FX tout en bornant la largeur de chevauchement.
        drums_width = min(act.drums_swap_width, 2.0)
        bass_width = min(act.bass_swap_width, 2.0)
    else:
        drums_width = act.drums_swap_width
        bass_width = act.bass_swap_width
        if transition_mode == "drum_relay":
            drums_width = min(drums_width, 4.0)
        # Le tempo peut être juste tout en laissant un relais tomber entre
        # deux temps forts. Pour garder B calé musicalement, les échanges de
        # drums/basse tombent toujours sur une frontière de mesure.
        phrase_step = 8.0 if total_beats >= 80.0 else 4.0
        grid_min = min(4.0, total_beats * 0.5)
        grid_max = max(grid_min, total_beats - grid_min)
        drums_mid = float(np.clip(round(drums_mid / phrase_step) * phrase_step, grid_min, grid_max))
        bass_mid = float(np.clip(round(bass_mid / 4.0) * 4.0, grid_min, grid_max))
        if total_beats >= 16.0:
            # L'action est une intention ; les enveloppes réelles décident du
            # temps de relais si elles montrent une amélioration nette. Cette
            # décision est identique quel que soit le mode créatif choisi : un
            # mode ne doit pas imposer une position centrale au mixeur.
            drums_mid = _choose_stem_handoff_beat(
                pair, stems_a["drums"], stems_b["drums"], drums_mid
            )
            bass_mid = _choose_stem_handoff_beat(
                pair, stems_a["bass"], stems_b["bass"], bass_mid
            )
    effective_cut = tension_cut_beats
    if transition_mode == "break_cut" and total_beats >= 8.0:
        effective_cut = float(np.clip(tension_cut_beats if tension_cut_beats >= 0.5 else 1.0, 0.5, 2.0))
    elif transition_mode == "bass_swap":
        effective_cut = 0.0

    if effective_cut > 0.0 and (total_beats >= 12.0 or (transition_mode == "break_cut" and total_beats >= 8.0)):
        cut = float(np.clip(effective_cut, 0.5, 2.0))
        drop_beat = float(np.clip(round(drums_mid / 4.0) * 4.0, 4.0, max(4.0, total_beats - 4.0)))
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
    elif not pair.tempo_matched:
        # Tempos incompatibles : relais séquentiel strict autour de drums_mid / bass_mid (zéro superposition).
        drums_a = 1.0 - _beats_to_ramp(pair, max(0.0, drums_mid - drums_width), drums_mid)
        swap_in = _beats_to_ramp(pair, drums_mid, min(total_beats, drums_mid + drums_width))
        bass_a = 1.0 - _beats_to_ramp(pair, max(0.0, bass_mid - bass_width), bass_mid)
        swap_bass = _beats_to_ramp(pair, bass_mid, min(total_beats, bass_mid + bass_width))
    elif transition_mode == "bass_swap":
        swap_in = _beats_to_ramp(
            pair,
            max(0.0, drums_mid - drums_width * 0.5),
            min(total_beats, drums_mid + drums_width * 0.5),
        )
        # Échange net des basses centré sur la frontière de mesure `bass_mid`.
        half_bass = min(0.25, 0.25 * bass_width)
        swap_bass = _beats_to_ramp(
            pair,
            max(0.0, bass_mid - half_bass),
            min(total_beats, bass_mid + half_bass),
        )
        drums_a = 1.0 - swap_in
        bass_a = 1.0 - swap_bass
    else:
        # Tempo compatible : les positions et largeurs choisies par l'action
        # restent indépendantes pour drums et basse.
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

    # `other` contient mélodies, pads et percussions résiduelles. Sa position
    # est une décision audio distincte de celle des drums et de la basse.
    preferred = 0.50 * total_beats
    handoff = (
        _choose_stem_handoff_beat(pair, stems_a["other"], stems_b["other"], preferred)
        if pair.tempo_matched and total_beats >= 16.0
        else preferred
    )
    if harmony_score is not None and harmony_score < 0.65:
        # En cas d'écart harmonique, éviter que les deux mélodies (`other`) jouent ensemble.
        fade_beats = float(np.clip(0.08 * total_beats, 2.0, 8.0))
        other_out = _beats_to_ramp(
            pair,
            max(0.0, handoff - fade_beats),
            handoff,
        )
        other_in = _beats_to_ramp(
            pair,
            min(total_beats, handoff + 1.0),
            min(total_beats, handoff + 1.0 + fade_beats),
        )
    else:
        # `other` contient mélodies, pads et percussions résiduelles. La
        # position est également issue de l'audio ; `other_overlap` ne décide
        # que de la largeur de la cohabitation.
        if act.other_overlap <= 0.65:
            fade_beats = float(np.clip(0.10 * total_beats, 2.0, 8.0))
            gap_beats = float(np.clip(0.04 * total_beats * (0.65 - act.other_overlap) / 0.65, 0.0, 3.0))
            a_out_start = max(0.0, handoff - fade_beats)
            b_in_start = min(total_beats, handoff + gap_beats)
            other_out = _beats_to_ramp(pair, a_out_start, handoff)
            other_in = _beats_to_ramp(pair, b_in_start, min(total_beats, b_in_start + fade_beats))
        else:
            overlap_span = float(
                np.clip((0.10 + 0.35 * act.other_overlap) * total_beats, 4.0, 0.60 * total_beats)
            )
            other_in = _beats_to_ramp(
                pair,
                max(0.0, handoff - 0.65 * overlap_span),
                min(total_beats, handoff + 0.35 * overlap_span),
            )
            other_out = _beats_to_ramp(
                pair,
                max(0.0, handoff - 0.35 * overlap_span),
                min(total_beats, handoff + 0.65 * overlap_span),
            )

    if transition_mode == "bass_swap":
        # Coupe stricte de `a_other` sur [lead_n : lead_n + trans_n] avec micro-fondu anti-clic 40 ms.
        fade_n = min(pair.lead_n, max(1, int(round(0.040 * pair.sr))))
        if fade_n > 0 and pair.lead_n > 0:
            gain_a_other = (1.0 - ramp(pair.total_n, pair.lead_n - fade_n, pair.lead_n)).astype(np.float32)
        else:
            gain_a_other = np.ones(pair.total_n, dtype=np.float32)
        if pair.lead_n < pair.total_n:
            gain_a_other[pair.lead_n :] = 0.0
    elif transition_mode == "drum_relay":
        # Extinction nette de `a_other` sur le dernier bloc avant le drop B.
        fade_end = max(min(4.0, total_beats * 0.5), drums_mid)
        fade_start = max(0.0, fade_end - min(4.0, 0.25 * total_beats))
        gain_a_other = (1.0 - _beats_to_ramp(pair, fade_start, fade_end)).astype(np.float32)
        drop_idx = min(pair.total_n, pair.lead_n + pair.beat(fade_end))
        gain_a_other[drop_idx:] = 0.0
    elif transition_mode == "break_cut" and total_beats >= 8.0:
        drop_beat = float(np.clip(round(drums_mid / 4.0) * 4.0, 4.0, max(4.0, total_beats - 4.0)))
        cut = float(np.clip(effective_cut, 0.5, 2.0))
        cut_start = max(0.0, drop_beat - cut)
        gain_a_other = (1.0 - _beats_to_ramp(pair, cut_start, min(drop_beat, cut_start + 0.15))).astype(np.float32)
        drop_idx = min(pair.total_n, pair.lead_n + pair.beat(drop_beat))
        gain_a_other[drop_idx:] = 0.0
    else:
        gain_a_other = np.sqrt(1.0 - other_out)
    gain_b_other = np.sqrt(other_in)

    a_out = act.a_vocal_out_pos * total_beats
    b_in = act.b_vocal_in_pos * total_beats
    if pair.tempo_matched:
        # Une entrée vocale doit tomber sur une subdivision musicale de A. Les
        # effets restent libres, mais leur déclenchement ne peut pas déplacer
        # une phrase de quelques fractions de temps et donner l'impression d'un
        # retard sur le beat.
        vocal_grid = 4.0
        a_out = float(np.clip(round(a_out / vocal_grid) * vocal_grid, 0.0, total_beats))
        b_in = float(np.clip(round(b_in / vocal_grid) * vocal_grid, 0.0, total_beats))
    # Les voix restent une décision indépendante de la rythmique.
    forced_echo = act.a_echo_throw
    forced_hpf = act.a_hpf_sweep
    forced_b_lpf = act.b_lpf_intro
    forced_loop = act.loop_a_beats
    if is_discrete:
        if transition_mode == "filter_echo_out":
            forced_hpf = max(forced_hpf, 0.45)
            forced_echo = max(forced_echo, 0.45)
            forced_loop = 0.0
        elif transition_mode == "loop_riser":
            if total_beats >= 12.0:
                forced_loop = forced_loop if forced_loop >= 2.0 else (4.0 if total_beats >= 24.0 else 2.0)
            forced_b_lpf = max(forced_b_lpf, 0.45)
            forced_hpf = max(forced_hpf, 0.40)
        elif transition_mode in ("bass_swap", "drum_relay", "break_cut"):
            forced_loop = 0.0

    if a_out - b_in > 8.0:
        # Empêche un long conflit chaotique (> 8 temps), tout en autorisant un chevauchement contrôlé <= 8 temps.
        if b_in >= 4.0:
            a_out = max(1.0, b_in + 4.0)
        else:
            b_in = min(total_beats - 1.5, a_out - 4.0)
        forced_echo = max(forced_echo, 0.40)
    gain_voc_a = 1.0 - _beats_to_ramp(pair, max(0.0, a_out - act.vocal_ramp_beats), a_out)
    gain_voc_b = _beats_to_ramp(pair, b_in, min(total_beats, b_in + act.vocal_ramp_beats))
    if a_out > b_in:
        # Atténue légèrement la voix de A pendant le chevauchement pour que B reste lisible.
        duck_a = 1.0 - 0.35 * _beats_to_ramp(pair, b_in, min(total_beats, b_in + 2.0))
        gain_voc_a = gain_voc_a * duck_a
    overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_voc_a, gain_voc_b)
    boundary_cost = vocal_boundary_cost(
        pair, stems_a["vocals"], stems_b["vocals"], a_out, b_in, act.vocal_ramp_beats
    )

    return StemPlan(
        gains_a={
            "drums": drums_a,
            "bass": bass_a,
            "other": gain_a_other,
            "vocals": gain_voc_a,
        },
        gains_b={
            "drums": swap_in,
            "bass": swap_bass,
            "other": gain_b_other,
            "vocals": gain_voc_b,
        },
        a_vocal_out_beat=a_out,
        b_vocal_in_beat=b_in,
        vocal_overlap=overlap,
        vocal_boundary_cost=boundary_cost,
        a_hpf_sweep=forced_hpf,
        a_echo_throw=forced_echo,
        b_lpf_intro=forced_b_lpf,
        loop_a_beats=forced_loop,
        sr=pair.sr,
        period_a=pair.period_a,
        lead_n=pair.lead_n,
        trans_n=pair.trans_n,
        archetype=transition_mode,
    )


def passes_archetype_invariants(
    pair: PairWindows,
    action: StemAction,
    plan: StemPlan,
    archetype: str,
    *,
    harmony_score: float | None = None,
    tension_cut_beats: float = 0.0,
) -> bool:
    """Vérifie les invariants musicaux durs d'un archétype M2 (voix, tempo, FX, harmonie)."""
    if plan.vocal_overlap > 0.02:
        return False
    if archetype == "bass_swap":
        return (
            pair.tempo_matched
            and plan.loop_a_beats == 0.0
            and action.loop_a_beats == 0.0
            and tension_cut_beats == 0.0
            and action.other_overlap <= 0.45
            and (harmony_score is None or harmony_score >= 0.55)
        )
    if archetype == "drum_relay":
        max_drums_width = 4.0 if pair.tempo_matched else 2.0
        return (
            plan.loop_a_beats == 0.0
            and action.loop_a_beats == 0.0
            and action.drums_swap_width <= max_drums_width
        )
    if archetype == "filter_echo_out":
        return (
            action.a_hpf_sweep >= 0.45
            and action.a_echo_throw >= 0.45
            and plan.a_hpf_sweep >= 0.45
            and plan.a_echo_throw >= 0.45
            and plan.loop_a_beats == 0.0
            and action.loop_a_beats == 0.0
        )
    if archetype == "loop_riser":
        return (
            pair.tempo_matched
            and pair.trans_beats >= 12
            and action.loop_a_beats >= 2.0
            and plan.loop_a_beats >= 2.0
            and (harmony_score is None or harmony_score >= 0.62)
        )
    if archetype == "break_cut":
        return (
            pair.trans_beats >= 8
            and 0.5 <= tension_cut_beats <= 2.0
            and action.loop_a_beats == 0.0
            and plan.loop_a_beats == 0.0
        )
    return True


def plan_stem_transition(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> StemPlan:
    """Gabarit rythmique fixe + placement optimisé des voix. `stems_*` déjà sur la ligne de temps."""
    best: tuple[float, float, float] | None = None
    step = 4 if pair.trans_beats >= 64 else GRID_STEP_BEATS
    ramp_beats = 6.0 if pair.trans_beats >= 48 else VOCAL_RAMP_BEATS
    positions = list(range(0, int(pair.trans_beats) + 1, step))
    hop = max(1, int(ENVELOPE_HOP_SEC * pair.sr))
    env_a = _frame_envelope(stems_a["vocals"], hop)
    env_b = _frame_envelope(stems_b["vocals"], hop)
    gains_a_by_pos = {
        a_out: 1.0 - _beats_to_ramp(pair, a_out - ramp_beats, a_out)
        for a_out in positions
    }
    gains_b_by_pos = {
        b_in: _beats_to_ramp(pair, b_in, b_in + ramp_beats)
        for b_in in positions
    }
    for a_out in positions:
        gain_a = gains_a_by_pos[a_out]
        for b_in in positions:
            gain_b = gains_b_by_pos[b_in]
            overlap = _vocal_overlap_from_env(pair, env_a, env_b, gain_a, gain_b, hop)
            boundary = _vocal_boundary_cost_from_env(
                pair, env_a, env_b, float(a_out), float(b_in), ramp_beats, hop
            )
            a_frac = a_out / float(pair.trans_beats)
            b_frac = b_in / float(pair.trans_beats)
            if pair.trans_beats >= 48:
                # Sans biais fixe : le placement vocal dépend uniquement du chevauchement réel et des limites de phrases.
                cost = overlap + 0.25 * boundary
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


def _apply_progressive_filter(
    signal: np.ndarray,
    sr: int,
    cutoff_hz: float,
    btype: str,
    blend_curve: np.ndarray,
) -> np.ndarray:
    """Fait glisser progressivement un signal brut vers sa version filtrée (HPF/LPF)."""
    nyquist = 0.5 * sr
    safe_cutoff = float(np.clip(cutoff_hz, 40.0, nyquist * 0.85))
    sos = butter(2, safe_cutoff, btype=btype, fs=sr, output="sos")
    # Filtrage à phase nulle (sosfiltfilt) pour éviter le filtrage en peigne lors du mélange sec/filtré.
    filtered = (
        sosfiltfilt(sos, signal, axis=1).astype(np.float32)
        if signal.shape[1] > 24
        else sosfilt(sos, signal, axis=1).astype(np.float32)
    )
    wet = np.clip(blend_curve, 0.0, 1.0).astype(np.float32)
    return signal * (1.0 - wet) + filtered * wet


def _apply_echo_throw(
    vocals: np.ndarray,
    gain_curve: np.ndarray,
    sr: int,
    period_sec: float,
    trigger_sample: int,
    amount: float,
) -> np.ndarray:
    """Ajoute une queue d'écho synchronisée au tempo (1/2 temps) sur la sortie vocale."""
    if amount <= 0.05 or trigger_sample <= 0 or trigger_sample >= vocals.shape[1]:
        return vocals * gain_curve
    delay_n = max(1, int(round(0.5 * period_sec * sr)))
    win_n = min(trigger_sample, max(1, int(round(2.0 * period_sec * sr))))
    slice_start = max(0, trigger_sample - win_n)
    dry_source = vocals[:, slice_start:trigger_sample] * gain_curve[slice_start:trigger_sample]
    out = vocals * gain_curve
    total_n = out.shape[1]
    for tap, decay in enumerate((0.45, 0.24, 0.12), start=1):
        dst_start = trigger_sample + (tap - 1) * delay_n
        if dst_start >= total_n:
            break
        dst_end = min(total_n, dst_start + dry_source.shape[1])
        copy_n = dst_end - dst_start
        out[:, dst_start:dst_end] += dry_source[:, :copy_n] * (amount * decay)
    return out


def _apply_tail_loop(
    signal: np.ndarray,
    sr: int,
    period_sec: float,
    start_sample: int,
    end_sample: int,
    loop_beats: float,
) -> np.ndarray:
    """Répète proprement une boucle de `loop_beats` temps sur la queue de sortie."""
    if loop_beats < 1.0 or start_sample <= 0:
        return signal
    loop_n = max(1, int(round(loop_beats * period_sec * sr)))
    src_start = max(0, start_sample - loop_n)
    src_end = min(signal.shape[1], src_start + loop_n)
    motif = signal[:, src_start:src_end]
    if motif.shape[1] < 64:
        return signal
    out = signal.copy()
    cursor = start_sample
    limit = min(signal.shape[1], end_sample)
    xfade = min(max(16, int(round(0.005 * sr))), motif.shape[1] // 4)
    fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)[None, :]
    fade_out = 1.0 - fade_in
    while cursor < limit:
        chunk = min(motif.shape[1], limit - cursor)
        if chunk > xfade and cursor >= xfade:
            out[:, cursor : cursor + xfade] = out[:, cursor : cursor + xfade] * fade_out + motif[:, :xfade] * fade_in
            out[:, cursor + xfade : cursor + chunk] = motif[:, xfade:chunk]
        else:
            out[:, cursor : cursor + chunk] = motif[:, :chunk]
        cursor += chunk
    return out


def _apply_stutter(
    signal: np.ndarray,
    sr: int,
    period_sec: float,
    start_sample: int,
    duration_samples: int,
    intensity: float,
) -> np.ndarray:
    """Répète un motif court avec des bords fondus, sans clic ni débordement."""
    total_n = signal.shape[1]
    if total_n < 32 or duration_samples <= 0 or start_sample >= total_n:
        return signal
    start = max(0, int(start_sample))
    end = min(total_n, start + int(duration_samples))
    if end - start < 16:
        return signal
    amount = float(np.clip(intensity, 0.0, 1.0))
    motif_n = int(np.clip(round(max(0.06, period_sec * 0.5) * sr), 32, end - start))
    motif_start = max(0, start - motif_n)
    motif = signal[:, motif_start : motif_start + motif_n]
    if motif.shape[1] < 16:
        return signal

    out = signal.copy()
    cursor = start
    crossfade = min(max(8, int(round(0.008 * sr))), motif.shape[1] // 3, (end - start) // 3)
    while cursor < end:
        chunk = min(motif.shape[1], end - cursor)
        repeated = motif[:, np.arange(chunk) % motif.shape[1]]
        if crossfade >= 2 and chunk >= crossfade * 2:
            fade_in = np.linspace(0.0, 1.0, crossfade, dtype=np.float32)[None, :]
            fade_out = 1.0 - fade_in
            repeated[:, :crossfade] = (
                signal[:, cursor : cursor + crossfade] * fade_out
                + repeated[:, :crossfade] * fade_in
            )
            tail_start = chunk - crossfade
            repeated[:, tail_start:] = (
                repeated[:, tail_start:] * fade_out
                + signal[:, cursor + tail_start : cursor + chunk] * fade_in
            )
        out[:, cursor : cursor + chunk] = (
            signal[:, cursor : cursor + chunk] * (1.0 - amount)
            + repeated * amount
        )
        cursor += chunk
    return out


def _apply_silence_cut(
    signal: np.ndarray,
    start_sample: int,
    duration_samples: int,
    intensity: float,
) -> np.ndarray:
    """Creuse brièvement le signal avec une enveloppe douce plutôt qu'un mute brutal."""
    total_n = signal.shape[1]
    if total_n < 16 or duration_samples <= 0 or start_sample >= total_n:
        return signal
    start = max(0, int(start_sample))
    end = min(total_n, start + int(duration_samples))
    if end - start < 8:
        return signal
    amount = float(np.clip(intensity, 0.0, 1.0))
    length = end - start
    edge = min(max(4, length // 4), max(4, int(0.018 * 44100)))
    curve = np.ones(length, dtype=np.float32)
    if edge * 2 >= length:
        curve[:] = 1.0 - amount
    else:
        curve[edge : length - edge] = 1.0 - amount
        curve[:edge] = np.linspace(1.0, 1.0 - amount, edge, dtype=np.float32)
        curve[length - edge :] = np.linspace(1.0 - amount, 1.0, edge, dtype=np.float32)
    out = signal.copy()
    out[:, start:end] *= curve[None, :]
    return out


def _apply_reverse_throw(
    signal: np.ndarray,
    start_sample: int,
    duration_samples: int,
    intensity: float,
) -> np.ndarray:
    """Mélange un court fragment inversé avec son signal, sans inverser toute la piste."""
    total_n = signal.shape[1]
    if total_n < 16 or duration_samples <= 0 or start_sample >= total_n:
        return signal
    start = max(0, int(start_sample))
    end = min(total_n, start + int(duration_samples))
    if end - start < 16:
        return signal
    amount = float(np.clip(intensity, 0.0, 1.0))
    segment = signal[:, start:end]
    reversed_segment = segment[:, ::-1]
    length = end - start
    edge = min(max(4, length // 5), max(4, int(0.012 * 44100)))
    envelope = np.ones(length, dtype=np.float32) * amount
    if edge * 2 < length:
        envelope[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)
        envelope[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)
    out = signal.copy()
    out[:, start:end] = segment * (1.0 - envelope[None, :]) + reversed_segment * envelope[None, :]
    return out


def _apply_creative_tool(
    signal: np.ndarray,
    tool: CreativeTool,
    *,
    sr: int,
    period_sec: float,
    lead_n: int,
) -> np.ndarray:
    start_sample = lead_n + int(round(tool.start_beat * period_sec * sr))
    duration_samples = max(1, int(round(tool.duration_beats * period_sec * sr)))
    if tool.kind == "stutter":
        return _apply_stutter(signal, sr, period_sec, start_sample, duration_samples, tool.intensity)
    if tool.kind == "silence_cut":
        return _apply_silence_cut(signal, start_sample, duration_samples, tool.intensity)
    if tool.kind == "reverse_throw":
        return _apply_reverse_throw(signal, start_sample, duration_samples, tool.intensity)
    return signal


def mix_stems(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    plan: StemPlan,
    tool_chain: Sequence[CreativeTool] = (),
) -> np.ndarray:
    total_n = stems_a[STEM_NAMES[0]].shape[1]
    mix = np.zeros_like(stems_a[STEM_NAMES[0]])

    a_other = stems_a["other"].copy()
    a_drums = stems_a["drums"].copy()
    a_vocals = stems_a["vocals"].copy()
    b_other = stems_b["other"].copy()
    b_drums = stems_b["drums"].copy()
    b_vocals = stems_b["vocals"].copy()
    if plan.loop_a_beats >= 1.0 and plan.trans_n > 0:
        beat_n = max(1, int(round(plan.period_a * plan.sr)))
        loop_beat = max(1, int(round(0.60 * (plan.trans_n / float(beat_n)))))
        loop_start = min(total_n - 1, plan.lead_n + loop_beat * beat_n)
        loop_end = min(total_n, plan.lead_n + plan.trans_n)
        a_drums = _apply_tail_loop(a_drums, plan.sr, plan.period_a, loop_start, loop_end, plan.loop_a_beats)
        a_other = _apply_tail_loop(a_other, plan.sr, plan.period_a, loop_start, loop_end, plan.loop_a_beats)

    if plan.a_hpf_sweep > 0.05 and plan.trans_n > 0:
        sweep_a = ramp(total_n, plan.lead_n + int(0.35 * plan.trans_n), plan.lead_n + plan.trans_n) * plan.a_hpf_sweep
        a_other = _apply_progressive_filter(a_other, plan.sr, 650.0, "high", sweep_a)
        a_drums = _apply_progressive_filter(a_drums, plan.sr, 420.0, "high", sweep_a * 0.75)
    elif plan.trans_n > 0:
        # Dégage doucement les bas-médiums de A (240 Hz) pour éviter la bouillie harmonique quand B entre.
        carve_a = ramp(total_n, plan.lead_n + int(0.25 * plan.trans_n), plan.lead_n + int(0.85 * plan.trans_n)) * 0.65
        a_other = _apply_progressive_filter(a_other, plan.sr, 240.0, "high", carve_a)

    if plan.b_lpf_intro > 0.05 and plan.trans_n > 0:
        open_b = (1.0 - ramp(total_n, plan.lead_n, plan.lead_n + int(0.45 * plan.trans_n))) * plan.b_lpf_intro
        b_other = _apply_progressive_filter(b_other, plan.sr, 950.0, "low", open_b)
        # Le filtre d'intro concerne le tapis mélodique, pas les transitoires
        # de batterie : filtrer B jusqu'à 1.2 kHz le rendait sourd et lointain.

    for raw_tool in tool_chain:
        try:
            tool = raw_tool.clamped(plan.trans_n / max(1.0, plan.period_a * plan.sr))
        except (AttributeError, TypeError, ValueError):
            continue
        target_map = {
            "a_drums": ("a", "drums"),
            "a_other": ("a", "other"),
            "a_vocals": ("a", "vocals"),
            "b_drums": ("b", "drums"),
            "b_other": ("b", "other"),
            "b_vocals": ("b", "vocals"),
        }
        deck_name, stem_name = target_map.get(tool.target, ("", ""))
        if not deck_name:
            continue
        source = {
            ("a", "drums"): a_drums,
            ("a", "other"): a_other,
            ("a", "vocals"): a_vocals,
            ("b", "drums"): b_drums,
            ("b", "other"): b_other,
            ("b", "vocals"): b_vocals,
        }[(deck_name, stem_name)]
        updated = _apply_creative_tool(
            source,
            tool,
            sr=plan.sr,
            period_sec=plan.period_a,
            lead_n=plan.lead_n,
        )
        if deck_name == "a" and stem_name == "drums":
            a_drums = updated
        elif deck_name == "a" and stem_name == "other":
            a_other = updated
        elif deck_name == "a":
            a_vocals = updated
        elif stem_name == "drums":
            b_drums = updated
        elif stem_name == "other":
            b_other = updated
        else:
            b_vocals = updated

    voc_a_trigger = plan.lead_n + int(round(plan.a_vocal_out_beat * plan.period_a * plan.sr))
    voc_a_out = _apply_echo_throw(
        a_vocals,
        plan.gains_a["vocals"],
        plan.sr,
        plan.period_a,
        voc_a_trigger,
        plan.a_echo_throw,
    )

    if plan.trans_n > 0:
        # Coupe le sous-grave < 140 Hz des stems `other` sur la fenêtre de transition.
        t0 = max(0, plan.lead_n)
        t1 = min(total_n, plan.lead_n + plan.trans_n)
        if t1 > t0:
            _, a_other_hp = _lr4_split(a_other, plan.sr, CROSSOVER_HZ)
            _, b_other_hp = _lr4_split(b_other, plan.sr, CROSSOVER_HZ)
            a_other[:, t0:t1] = a_other_hp[:, t0:t1]
            b_other[:, t0:t1] = b_other_hp[:, t0:t1]
            edge_n = min(max(1, int(round(0.015 * plan.sr))), t0)
            if edge_n > 1:
                w = np.linspace(0.0, 1.0, edge_n, dtype=np.float32)[None, :]
                a_other[:, t0 - edge_n : t0] = (
                    a_other[:, t0 - edge_n : t0] * (1.0 - w) + a_other_hp[:, t0 - edge_n : t0] * w
                )
                b_other[:, t0 - edge_n : t0] = (
                    b_other[:, t0 - edge_n : t0] * (1.0 - w) + b_other_hp[:, t0 - edge_n : t0] * w
                )
            tail_n = min(max(1, int(round(0.015 * plan.sr))), total_n - t1)
            if tail_n > 1:
                w_tail = np.linspace(1.0, 0.0, tail_n, dtype=np.float32)[None, :]
                a_other[:, t1 : t1 + tail_n] = (
                    a_other[:, t1 : t1 + tail_n] * (1.0 - w_tail) + a_other_hp[:, t1 : t1 + tail_n] * w_tail
                )
                b_other[:, t1 : t1 + tail_n] = (
                    b_other[:, t1 : t1 + tail_n] * (1.0 - w_tail) + b_other_hp[:, t1 : t1 + tail_n] * w_tail
                )

    a_drums_low, a_drums_high = _lr4_split(a_drums, plan.sr, CROSSOVER_HZ)
    b_drums_low, b_drums_high = _lr4_split(b_drums, plan.sr, CROSSOVER_HZ)
    a_bass_low, a_bass_high = _lr4_split(stems_a["bass"], plan.sr, CROSSOVER_HZ)
    b_bass_low, b_bass_high = _lr4_split(stems_b["bass"], plan.sr, CROSSOVER_HZ)

    a_drums_low_gain = np.clip(
        plan.gains_a["drums"] * (1.0 - plan.gains_b["drums"] * plan.gains_b["bass"]),
        0.0,
        1.0,
    ).astype(np.float32)
    b_drums_low_gain = np.clip(
        plan.gains_b["drums"] * (1.0 - plan.gains_a["drums"] * plan.gains_a["bass"]),
        0.0,
        1.0,
    ).astype(np.float32)

    mix += a_drums_low * a_drums_low_gain + a_drums_high * plan.gains_a["drums"]
    mix += b_drums_low * b_drums_low_gain + b_drums_high * plan.gains_b["drums"]
    if plan.archetype == "bass_swap" and plan.trans_n > 0:
        beat_n = max(1, int(round(plan.period_a * plan.sr)))
        crossings = np.where(plan.gains_b["bass"] >= 0.5)[0]
        switch_idx = int(crossings[0]) if crossings.size > 0 else (plan.lead_n + plan.trans_n // 2)
        high_ramp = ramp(total_n, max(0, switch_idx - beat_n), min(total_n, switch_idx + beat_n))
        mix += a_bass_low * plan.gains_a["bass"] + b_bass_low * plan.gains_b["bass"]
        mix += a_bass_high * (1.0 - high_ramp) + b_bass_high * high_ramp
    else:
        mix += (a_bass_low + a_bass_high) * plan.gains_a["bass"]
        mix += (b_bass_low + b_bass_high) * plan.gains_b["bass"]
    mix += a_other * plan.gains_a["other"] + b_other * plan.gains_b["other"]
    mix += voc_a_out + b_vocals * plan.gains_b["vocals"]
    return finalize(mix)


def baseline_vocal_overlap(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> float:
    """Chevauchement vocal du fondu stéréo classique (mêmes stems, mêmes enveloppes)."""
    fade = _beats_to_ramp(pair, 0.0, pair.trans_beats)
    return vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], np.sqrt(1.0 - fade), np.sqrt(fade))
