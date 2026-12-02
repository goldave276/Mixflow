"""Transition « consciente des stems » : MixWeaver-lite, sans apprentissage.

Au lieu d'un fondu stéréo unique, chaque stem (drums / bass / other / vocals) de A et
de B reçoit sa propre automation. Le gabarit rythmique est fixe (passage de relais de
la section rythmique à la mi-transition, mélodie qui se chevauche longuement) ; seul le
placement des voix est optimisé par recherche discrète pour minimiser le chevauchement
voix-sur-voix, le défaut le plus audible d'un mix stéréo de deux titres chantés.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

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
    filter_sweep: float = 0.0
    vocal_echo: float = 0.0
    loop_out_beats: float = 0.0

    def clamped(self) -> "StemAction":
        return StemAction(
            drums_swap_pos=float(np.clip(self.drums_swap_pos, 0.25, 0.75)),
            drums_swap_width=float(np.clip(self.drums_swap_width, 1.0, 8.0)),
            bass_swap_pos=float(np.clip(self.bass_swap_pos, 0.25, 0.75)),
            bass_swap_width=float(np.clip(self.bass_swap_width, 0.25, 6.0)),
            other_overlap=float(np.clip(self.other_overlap, 0.25, 1.0)),
            a_vocal_out_pos=float(np.clip(self.a_vocal_out_pos, 0.125, 1.0)),
            b_vocal_in_pos=float(np.clip(self.b_vocal_in_pos, 0.0, 0.875)),
            vocal_ramp_beats=float(np.clip(self.vocal_ramp_beats, 1.0, 6.0)),
            filter_sweep=float(np.clip(self.filter_sweep, -1.0, 1.0)),
            vocal_echo=float(np.clip(self.vocal_echo, 0.0, 1.0)),
            loop_out_beats=float(np.clip(self.loop_out_beats, 0.0, 8.0)),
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
                self.filter_sweep,
                self.vocal_echo,
                self.loop_out_beats,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def from_vector(values: np.ndarray | list[float]) -> "StemAction":
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size == 8:
            arr = np.concatenate([arr, np.zeros(3, dtype=np.float64)])
        elif arr.size != 11:
            raise ValueError(f"StemAction attend 8 ou 11 valeurs, reçu {arr.size}")
        return StemAction(*[float(v) for v in arr]).clamped()

    @property
    def quantized_loop_beats(self) -> int:
        if self.loop_out_beats >= 6.0:
            return 8
        if self.loop_out_beats >= 3.0:
            return 4
        if self.loop_out_beats >= 1.5:
            return 2
        if self.loop_out_beats >= 0.75:
            return 1
        return 0

    @property
    def echo_beat_fraction(self) -> float:
        if self.vocal_echo > 0.75:
            return 1.0
        if self.vocal_echo > 0.45:
            return 0.75
        if self.vocal_echo > 0.15:
            return 0.5
        return 0.0


def describe_stem_action(action: StemAction) -> str:
    """Résumé lisible des effets DJ choisis par l'IA."""
    parts: list[str] = []
    if action.bass_swap_width <= 0.75:
        parts.append("Bass cut")
    if action.filter_sweep > 0.15:
        parts.append(f"Filtre HPF A ({int(round(action.filter_sweep * 100))}%)")
    elif action.filter_sweep < -0.15:
        parts.append(f"Filtre LPF B ({int(round(abs(action.filter_sweep) * 100))}%)")
    else:
        parts.append("Filtre aucun")
    frac = action.echo_beat_fraction
    if frac > 0.0:
        label = "1t" if frac >= 1.0 else ("3/4t" if frac >= 0.75 else "1/2t")
        parts.append(f"Écho {label} voix A")
    else:
        parts.append("Écho aucun")
    loop_b = action.quantized_loop_beats
    parts.append(f"Boucle {loop_b}t" if loop_b > 0 else "Boucle aucune")
    return " · ".join(parts)


def action_signature(action: StemAction) -> str:
    """Signature discrète du style DJ (EQ/basses + filtre + écho + boucle) pour l'anti-répétition."""
    bass = "cut" if action.bass_swap_width <= 0.75 else ("short" if action.bass_swap_width <= 2.5 else "long")
    flt = "hpf" if action.filter_sweep > 0.15 else ("lpf" if action.filter_sweep < -0.15 else "none")
    frac = action.echo_beat_fraction
    echo = "1t" if frac >= 1.0 else ("3/4t" if frac >= 0.75 else ("1/2t" if frac > 0.0 else "none"))
    loop = f"loop{action.quantized_loop_beats}"
    return f"{bass}|{flt}|{echo}|{loop}"


@dataclass(frozen=True)
class StemPlan:
    gains_a: dict[str, np.ndarray]
    gains_b: dict[str, np.ndarray]
    a_vocal_out_beat: float
    b_vocal_in_beat: float
    vocal_overlap: float
    action: StemAction = field(default_factory=StemAction)
    pair: PairWindows | None = None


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


def build_stem_plan(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    action: StemAction,
) -> StemPlan:
    """Construit un `StemPlan` complet à partir d'un `StemAction` borné."""
    act = action.clamped()
    total_beats = float(pair.trans_beats)
    drums_mid = act.drums_swap_pos * total_beats
    bass_mid = act.bass_swap_pos * total_beats
    swap_in = _beats_to_ramp(
        pair,
        max(0.0, drums_mid - act.drums_swap_width * 0.5),
        min(total_beats, drums_mid + act.drums_swap_width * 0.5),
    )
    swap_bass = _beats_to_ramp(
        pair,
        max(0.0, bass_mid - act.bass_swap_width * 0.5),
        min(total_beats, bass_mid + act.bass_swap_width * 0.5),
    )
    other_in_end = total_beats * (0.25 + 0.50 * act.other_overlap)
    other_out_start = total_beats * (0.50 - 0.35 * act.other_overlap)
    other_in = _beats_to_ramp(pair, 0.0, other_in_end)
    other_out = _beats_to_ramp(pair, max(0.0, other_out_start), total_beats)

    a_out = act.a_vocal_out_pos * total_beats
    b_in = act.b_vocal_in_pos * total_beats
    gain_voc_a = 1.0 - _beats_to_ramp(pair, max(0.0, a_out - act.vocal_ramp_beats), a_out)
    gain_voc_b = _beats_to_ramp(pair, b_in, min(total_beats, b_in + act.vocal_ramp_beats))
    overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_voc_a, gain_voc_b)

    return StemPlan(
        gains_a={
            "drums": 1.0 - swap_in,
            "bass": 1.0 - swap_bass,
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
        action=act,
        pair=pair,
    )


def plan_stem_transition(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> StemPlan:
    """Gabarit rythmique fixe + placement optimisé des voix. `stems_*` déjà sur la ligne de temps."""
    best: tuple[float, float, float] | None = None
    positions = range(0, int(pair.trans_beats) + 1, GRID_STEP_BEATS)
    for a_out in positions:
        gain_a = 1.0 - _beats_to_ramp(pair, a_out - VOCAL_RAMP_BEATS, a_out)
        for b_in in positions:
            gain_b = _beats_to_ramp(pair, b_in, b_in + VOCAL_RAMP_BEATS)
            overlap = vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_a, gain_b)
            # Départage : garder la voix de A le plus tard possible, faire entrer celle de B tôt.
            cost = overlap - 0.02 * (a_out / pair.trans_beats) - 0.02 * (1.0 - b_in / pair.trans_beats)
            if best is None or cost < best[0]:
                best = (cost, float(a_out), float(b_in))
    assert best is not None
    _, a_out, b_in = best
    action = StemAction(
        a_vocal_out_pos=a_out / float(pair.trans_beats),
        b_vocal_in_pos=b_in / float(pair.trans_beats),
    )
    return build_stem_plan(pair, stems_a, stems_b, action)


def _apply_loop_out(stem: np.ndarray, pair: PairWindows, loop_beats: int) -> np.ndarray:
    """Boucle les derniers `loop_beats` de la première moitié de transition jusqu'à la sortie de A."""
    if loop_beats <= 0:
        return stem
    anchor = pair.lead_n + pair.trans_n // 2
    loop_len = pair.beat(float(loop_beats))
    end = min(stem.shape[1], pair.lead_n + pair.trans_n)
    if loop_len <= 64 or anchor - loop_len < 0 or anchor >= end:
        return stem
    out = stem.copy()
    motif = stem[:, anchor - loop_len : anchor]
    pos = anchor
    while pos < end:
        take = min(loop_len, end - pos)
        out[:, pos : pos + take] = motif[:, :take]
        pos += take
    return out


def _biquad_sos(sr: int, cutoff_hz: float, q: float, btype: str) -> np.ndarray:
    """Coefficients biquad passe-haut/passe-bas résonant (Audio EQ Cookbook) au format SOS (1, 6)."""
    fc = float(np.clip(cutoff_hz, 30.0, 0.45 * float(sr)))
    w0 = 2.0 * np.pi * fc / float(sr)
    cos_w0 = float(np.cos(w0))
    alpha = float(np.sin(w0)) / (2.0 * max(q, 0.5))
    a0 = 1.0 + alpha
    if btype == "highpass":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
    elif btype == "lowpass":
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
    else:
        raise ValueError(f"Type de filtre biquad inconnu : {btype}")
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.asarray([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_sweeping_filter(
    audio: np.ndarray,
    sr: int,
    start_idx: int,
    end_idx: int,
    fc_start: float,
    fc_end: float,
    q: float,
    btype: str,
) -> np.ndarray:
    """Balaye un filtre DJ 100 % wet en continu par blocs de ~25 ms avec état zi."""
    n_samples = audio.shape[1]
    s_idx = max(0, min(start_idx, n_samples))
    e_idx = max(s_idx, min(end_idx, n_samples))
    sweep_len = e_idx - s_idx
    if sweep_len < 64:
        return audio

    out = audio.copy()
    block = max(128, sr // 40)
    log_start = float(np.log(np.clip(fc_start, 30.0, 0.45 * float(sr))))
    log_end = float(np.log(np.clip(fc_end, 30.0, 0.45 * float(sr))))

    wet_buf = np.empty((audio.shape[0], sweep_len), dtype=np.float32)
    zi: np.ndarray | None = None
    pos = 0
    while pos < sweep_len:
        stop = min(sweep_len, pos + block)
        t = (pos + 0.5 * (stop - pos)) / float(sweep_len)
        fc = float(np.exp(log_start + (log_end - log_start) * t))
        sos = _biquad_sos(sr, fc, q, btype)
        chunk = audio[:, s_idx + pos : s_idx + stop].astype(np.float64)
        if zi is None:
            base_zi = sosfilt_zi(sos)
            zi = base_zi[:, None, :] * chunk[:, :1]
        filtered, zi = sosfilt(sos, chunk, axis=1, zi=zi)
        wet_buf[:, pos:stop] = filtered.astype(np.float32)
        pos = stop

    # Courte rampe cosinus aux bords pour éviter tout clic, cœur 100 % wet.
    blend = np.ones(sweep_len, dtype=np.float32)
    edge = max(16, min(block, sweep_len // 8))
    fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge, dtype=np.float32))
    blend[:edge] = fade
    if btype == "lowpass":
        blend[-edge:] = fade[::-1]
    out[:, s_idx:e_idx] = audio[:, s_idx:e_idx] * (1.0 - blend[None, :]) + wet_buf * blend[None, :]
    if btype == "highpass" and e_idx < n_samples:
        # Maintien du passe-haut final au-delà de la rampe de fermeture de A.
        sos_end = _biquad_sos(sr, float(np.exp(log_end)), q, "highpass")
        tail_chunk = audio[:, e_idx:].astype(np.float64)
        if zi is not None:
            tail_filt, _ = sosfilt(sos_end, tail_chunk, axis=1, zi=zi)
        else:
            tail_filt = sosfilt(sos_end, tail_chunk, axis=1)
        out[:, e_idx:] = tail_filt.astype(np.float32)
    return out


def _apply_echo_wash(
    work_a: dict[str, np.ndarray],
    pair: PairWindows,
    a_out_beat: float,
    intensity: float,
    beat_fraction: float,
) -> np.ndarray | None:
    """Construit un écho-wash DJ passe-bande ping-pong + queue reverb sur vocals + 0.55*other de A."""
    if intensity <= 0.15 or beat_fraction <= 0.0:
        return None
    total_n = pair.total_n
    delay = max(128, int(round(beat_fraction * pair.period_a * pair.sr)))
    capture_len = max(256, min(total_n, pair.beat(2.0)))
    trigger = min(total_n, max(capture_len, pair.lead_n + pair.beat(max(1.0, a_out_beat))))
    cap_start = trigger - capture_len
    if trigger + delay >= total_n or cap_start < 0:
        return None

    raw_slice = (
        work_a["vocals"][:, cap_start:trigger] + 0.55 * work_a["other"][:, cap_start:trigger]
    ).astype(np.float64)
    edge = max(32, min(capture_len // 4, int(0.04 * pair.sr)))
    win = np.ones(capture_len, dtype=np.float64)
    ramp_edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge, dtype=np.float64))
    win[:edge] = ramp_edge
    win[-edge:] = ramp_edge[::-1]
    raw_slice *= win[None, :]

    nyq = 0.5 * float(pair.sr)
    low = min(320.0 / max(nyq, 1.0), 0.30)
    high = min(4200.0 / max(nyq, 1.0), 0.85)
    if high <= low + 0.05:
        high = min(0.85, low + 0.10)
    sos = butter(2, [low, high], btype="bandpass", output="sos")
    washed = sosfilt(sos, raw_slice, axis=1).astype(np.float32)

    wash_tl = np.zeros((2, total_n), dtype=np.float32)
    pan_lr = (
        np.asarray([[1.0], [0.55]], dtype=np.float32),
        np.asarray([[0.55], [1.0]], dtype=np.float32),
    )
    for tap_idx, decay in enumerate((0.56, 0.39, 0.26, 0.17, 0.10), start=1):
        out_start = cap_start + delay * tap_idx
        if out_start >= total_n:
            break
        take = min(capture_len, total_n - out_start)
        pan = pan_lr[(tap_idx - 1) % 2]
        wash_tl[:, out_start : out_start + take] += washed[:, :take] * pan * np.float32(decay * intensity)

    # Queue de réverbération douce sur la nappe d'écho
    reverb_tl = np.zeros_like(wash_tl)
    for ms in (19, 37, 61):
        shift = max(64, int(round((ms / 1000.0) * pair.sr)))
        if shift < total_n:
            reverb_tl[:, shift:] += wash_tl[:, :-shift] * np.float32(0.18 * intensity)
    return wash_tl + reverb_tl


def mix_stems(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    plan: StemPlan,
) -> np.ndarray:
    pair = plan.pair
    act = plan.action
    loop_beats = act.quantized_loop_beats if pair is not None else 0

    work_a = {
        name: (_apply_loop_out(stems_a[name], pair, loop_beats) if pair is not None and loop_beats > 0 and name in ("drums", "other") else stems_a[name])
        for name in STEM_NAMES
    }
    work_b = dict(stems_b)

    if pair is not None and act.filter_sweep > 0.15:
        # Passe-haut de fermeture balayé 100 % wet sur A (drums + other + bass)
        s_idx = pair.lead_n + pair.beat(pair.trans_beats * 0.15)
        e_idx = pair.lead_n + pair.trans_n
        fc_end = min(0.42 * float(pair.sr), 900.0 + 2600.0 * act.filter_sweep)
        q = 1.0 + 0.65 * act.filter_sweep
        for name in ("drums", "other", "bass"):
            work_a[name] = _apply_sweeping_filter(
                work_a[name], pair.sr, s_idx, e_idx, 90.0, fc_end, q, "highpass"
            )
    elif pair is not None and act.filter_sweep < -0.15:
        # Passe-bas d'ouverture balayé 100 % wet sur B (drums + other)
        strength = abs(act.filter_sweep)
        s_idx = pair.lead_n
        e_idx = pair.lead_n + pair.beat(pair.trans_beats * 0.65)
        fc_start = max(260.0, 850.0 - 550.0 * strength)
        fc_end = min(0.45 * float(pair.sr), 16000.0)
        q = 1.0 + 0.55 * strength
        for name in ("drums", "other"):
            work_b[name] = _apply_sweeping_filter(
                work_b[name], pair.sr, s_idx, e_idx, fc_start, fc_end, q, "lowpass"
            )

    mix = np.zeros_like(stems_a[STEM_NAMES[0]])
    for name in STEM_NAMES:
        mix += work_a[name] * plan.gains_a[name] + work_b[name] * plan.gains_b[name]

    if pair is not None and act.vocal_echo > 0.15:
        wash = _apply_echo_wash(
            work_a, pair, plan.a_vocal_out_beat, act.vocal_echo, act.echo_beat_fraction
        )
        if wash is not None:
            mix += wash
    return finalize(mix)


def baseline_vocal_overlap(
    pair: PairWindows,
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
) -> float:
    """Chevauchement vocal du fondu stéréo classique (mêmes stems, mêmes enveloppes)."""
    fade = _beats_to_ramp(pair, 0.0, pair.trans_beats)
    return vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], np.sqrt(1.0 - fade), np.sqrt(fade))
