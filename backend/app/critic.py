"""Oreille interne : critique objectif d'une transition DJ à partir du signal mixé.

Le critique n'a besoin ni de la recette de transition ni des stems : il écoute le
résultat. Il mesure des défauts physiques connus (train de beats qui se
désaligne, basses qui s'additionnent, trou ou saut de volume, clipping, phase
stéréo) et les convertit en scores 0..1 via des tolérances.

Les tolérances démarrent sur des a priori puis peuvent être calibrées sur de
vraies transitions humaines (`calibrate_profile`) : ce qu'un humain accepte dans
ses démonstrations définit l'enveloppe « normale ».
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

ANALYSIS_SR = 22050
HOP = 512
EDGE_TRIM_SEC = 1.0
WINDOW_SEC = 4.0
WINDOW_HOP_SEC = 1.0

# Nom -> (tolérance, échelle) a priori. Pénalité = clip((brut - tolérance) / échelle).
PRIOR_PROFILE: dict[str, tuple[float, float]] = {
    "pulse_spread": (0.12, 0.35),
    "grid_shift": (0.06, 0.20),
    "tempo_gap_pct": (1.5, 4.0),
    "bass_spike_db": (1.5, 4.0),
    "loudness_dev_db": (4.0, 8.0),
    "other_clash_db": (1.5, 3.5),
    "hf_artefact_ratio": (0.04, 0.12),
    "clip_fraction": (0.0002, 0.002),
    "phase_issue": (0.0, 0.5),
}

UNCALIBRATED = frozenset({"grid_shift", "tempo_gap_pct"})

WEIGHTS: dict[str, float] = {
    "rhythm": 0.28,
    "bass": 0.22,
    "loudness": 0.22,
    "clarity": 0.12,
    "headroom": 0.08,
    "stereo": 0.08,
}


@dataclass(frozen=True)
class CriticProfile:
    limits: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(PRIOR_PROFILE))
    source: str = "prior"
    references: int = 0

    def to_json(self) -> dict[str, object]:
        return {
            "source": self.source,
            "references": self.references,
            "limits": {key: list(value) for key, value in self.limits.items()},
        }

    @staticmethod
    def from_json(payload: dict[str, object]) -> "CriticProfile":
        raw_limits = payload.get("limits")
        if not isinstance(raw_limits, dict):
            raise ValueError("profil critique invalide")
        limits = dict(PRIOR_PROFILE)
        for key, value in raw_limits.items():
            if key in PRIOR_PROFILE and isinstance(value, list) and len(value) == 2:
                limits[key] = (float(value[0]), float(value[1]))
        references = payload.get("references", 0)
        return CriticProfile(
            limits=limits,
            source=str(payload.get("source", "file")),
            references=int(references) if isinstance(references, (int, float)) else 0,
        )


@dataclass(frozen=True)
class CriticReport:
    overall: float
    scores: dict[str, float]
    raw: dict[str, float]
    profile_source: str

    def to_json(self) -> dict[str, object]:
        return {
            "overall": round(self.overall, 4),
            "scores": {key: round(value, 4) for key, value in self.scores.items()},
            "raw": {key: round(value, 5) for key, value in self.raw.items()},
            "profile_source": self.profile_source,
        }


def _as_stereo(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        return np.stack([data, data])
    if data.ndim == 2 and data.shape[0] > 2 and data.shape[1] <= 2:
        data = data.T
    if data.ndim != 2 or data.shape[0] not in (1, 2):
        raise ValueError("audio attendu en (canaux, échantillons)")
    return np.repeat(data, 2, axis=0) if data.shape[0] == 1 else data


def _frame_rms_db(signal: np.ndarray, sample_rate: int, window_sec: float, hop_sec: float) -> np.ndarray:
    window = max(1, int(window_sec * sample_rate))
    hop = max(1, int(hop_sec * sample_rate))
    if signal.size < window:
        padded = np.zeros(window, dtype=np.float32)
        padded[: signal.size] = signal
        signal = padded
    count = 1 + (signal.size - window) // hop
    squared = signal.astype(np.float64) ** 2
    cumulative = np.concatenate([[0.0], np.cumsum(squared)])
    starts = np.arange(count) * hop
    energy = (cumulative[starts + window] - cumulative[starts]) / window
    return 10.0 * np.log10(energy + 1e-12)


def emphasis(onset: np.ndarray) -> np.ndarray:
    """Garde les attaques franches (écart positif à la moyenne, au carré).

    L'enveloppe brute a un gros plancher continu qui écrase la cohérence de phase
    sur de la vraie musique syncopée ; ceci triple le contraste mesuré.
    """
    return np.clip(onset - float(np.mean(onset)), 0.0, None) ** 2


def _trim_bounds(stereo: np.ndarray, sample_rate: int, floor_db: float = -60.0) -> tuple[int, int]:
    """Retourne les bornes utiles sans silence numérique en tête/queue."""
    mono = np.mean(stereo, axis=0)
    frame = max(1, int(0.1 * sample_rate))
    count = mono.size // frame
    if count < 3:
        return 0, stereo.shape[1]
    energy = np.mean(mono[: count * frame].reshape(count, frame) ** 2, axis=1)
    audible = np.where(10.0 * np.log10(energy + 1e-12) > floor_db)[0]
    if audible.size == 0:
        return 0, stereo.shape[1]
    return int(audible[0] * frame), int((audible[-1] + 1) * frame)


def _trim_silence(stereo: np.ndarray, sample_rate: int, floor_db: float = -60.0) -> np.ndarray:
    """Retire le silence numérique en tête/queue (padding conteneur), pas les trous internes."""
    start, end = _trim_bounds(stereo, sample_rate, floor_db)
    return stereo[:, start:end]


def _coherence(weights: np.ndarray, period: float, offset: int = 0) -> complex:
    index = np.arange(weights.size, dtype=np.float64) + offset
    total = float(np.sum(weights))
    if total <= 1e-9:
        return 0j
    return complex(np.sum(weights * np.exp(-2j * np.pi * index / period)) / total)


def _coherence_batch(onset: np.ndarray, periods: np.ndarray, offset: int = 0) -> np.ndarray:
    """Calcule la cohérence de phase complexe sur un vecteur de périodes candidates."""
    weights = np.asarray(onset, dtype=np.float64).ravel()
    cand_periods = np.asarray(periods, dtype=np.float64).ravel()
    total = float(np.sum(weights))
    if total <= 1e-9 or weights.size == 0 or cand_periods.size == 0:
        return np.zeros(cand_periods.shape, dtype=np.complex128)
    index = np.arange(weights.size, dtype=np.float64) + offset
    phases = np.exp(-2j * np.pi * index[:, None] / cand_periods[None, :])
    return (weights @ phases) / total


def _base_period_frames(onset: np.ndarray) -> float:
    bpm = float(
        np.asarray(
            librosa.feature.tempo(onset_envelope=onset, sr=ANALYSIS_SR, hop_length=HOP, start_bpm=100)
        ).reshape(-1)[0]
    )
    if bpm <= 0:
        bpm = 100.0
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 150.0:
        bpm /= 2.0
    return 60.0 / bpm * ANALYSIS_SR / HOP


def fit_grid(onset: np.ndarray, offset: int, base_period: float) -> tuple[float, float, float, float]:
    """Ajuste période et position de beat d'un côté. Retourne (période, n0, confiance, bruit).

    `bruit` = meilleure cohérence sur des périodes sans lien rythmique (x1.37 à x1.45, hors polyrythmies 4:3 et 3:2 fréquentes en afro) :
    une grille n'est crédible que si sa confiance dépasse nettement ce plancher.
    """
    candidates = base_period * (1.0 + np.linspace(-0.06, 0.06, 241))
    values = _coherence_batch(onset, candidates, offset)
    mags = np.abs(values)
    best_idx = int(np.argmax(mags))
    if float(mags[best_idx]) <= 0.0:
        return float(base_period), 0.0, 0.0, 0.0
    best_period = float(candidates[best_idx])
    best_value = complex(values[best_idx])
    n0 = (-float(np.angle(best_value)) * best_period / (2.0 * np.pi)) % best_period
    foreign = best_period * np.linspace(1.37, 1.45, 81)
    noise = float(np.max(np.abs(_coherence_batch(onset, foreign, offset))))
    return best_period, n0, float(mags[best_idx]), noise


def _select_best_harmonic_period(onset: np.ndarray, base_period: float) -> float:
    """Choisit le multiple harmonique (1, 3:2, 2:3, 2:1, 1:2) maximisant le rapport signal/bruit."""
    min_period = 60.0 / 165.0 * ANALYSIS_SR / HOP
    max_period = 60.0 / 70.0 * ANALYSIS_SR / HOP
    best_period = base_period
    best_snr = -1.0
    seen: list[float] = []
    for mult in (1.0, 1.5, 2.0 / 3.0, 0.5, 2.0):
        cand = base_period * mult
        if not (min_period <= cand <= max_period):
            continue
        if any(abs(cand - prev) < 0.5 for prev in seen):
            continue
        seen.append(cand)
        p_fit, _, conf, noise = fit_grid(onset, 0, cand)
        snr = conf / max(noise, 0.04)
        score = snr * (1.05 if mult == 1.0 else 1.0)
        if conf >= max(0.10, 1.2 * noise) and score > best_snr:
            best_snr = score
            best_period = p_fit
    return best_period


def _pair_grid_gap(
    seg_a: np.ndarray,
    off_a: int,
    seg_b: np.ndarray,
    off_b: int,
    base_period: float,
) -> tuple[float, float, float]:
    period_a, n0_a, conf_a, noise_a = fit_grid(seg_a, off_a, base_period)
    period_b, n0_b, conf_b, noise_b = fit_grid(seg_b, off_b, base_period)
    if conf_a < max(0.12, 1.4 * noise_a) or conf_b < max(0.12, 1.4 * noise_b):
        return 0.0, 0.0, 0.0
    midpoint = 0.5 * (off_a + seg_a.size + off_b)
    beat_a = n0_a + round((midpoint - n0_a) / period_a) * period_a
    beat_b = n0_b + round((midpoint - n0_b) / period_b) * period_b
    mean_period = 0.5 * (period_a + period_b)
    delta = (beat_a - beat_b) / mean_period
    delta = (delta + 0.5) % 1.0 - 0.5
    tempo_gap = abs(period_a - period_b) / mean_period * 100.0
    return float(abs(delta)), float(tempo_gap), 1.0


def _grid_discontinuity(onset: np.ndarray, base_period: float) -> tuple[float, float, float]:
    """Compare la grille de beats en tête, milieu (si long) et queue de la transition."""
    size = onset.size
    third = size // 3
    if third < int(3 * ANALYSIS_SR / HOP):
        return 0.0, 0.0, 0.0
    head = onset[:third]
    tail_offset = size - third
    tail = onset[tail_offset:]
    shift_ht, gap_ht, ok_ht = _pair_grid_gap(head, 0, tail, tail_offset, base_period)
    if ok_ht == 0.0:
        return 0.0, 0.0, 0.0
    # Transitions longues (>= 24 s) : vérifier aussi qu'aucune dérive n'apparaît au milieu.
    if size >= int(24.0 * ANALYSIS_SR / HOP):
        mid_start = (size - third) // 2
        mid = onset[mid_start : mid_start + third]
        shift_hm, gap_hm, ok_hm = _pair_grid_gap(head, 0, mid, mid_start, base_period)
        shift_mt, gap_mt, ok_mt = _pair_grid_gap(mid, mid_start, tail, tail_offset, base_period)
        if ok_hm > 0.0:
            shift_ht = max(shift_ht, shift_hm)
            gap_ht = max(gap_ht, gap_hm)
        if ok_mt > 0.0:
            shift_ht = max(shift_ht, shift_mt)
            gap_ht = max(gap_ht, gap_mt)
    return shift_ht, gap_ht, 1.0


def _rhythm_metrics(mono: np.ndarray) -> tuple[float, float, float, float]:
    mel = librosa.feature.melspectrogram(
        y=mono, sr=ANALYSIS_SR, n_fft=1024, hop_length=HOP, n_mels=64, fmax=ANALYSIS_SR / 2
    )
    log_mel = librosa.power_to_db(mel, ref=1.0)
    onset_full = librosa.onset.onset_strength(S=log_mel, sr=ANALYSIS_SR, hop_length=HOP)
    onset_low = librosa.onset.onset_strength(S=log_mel[:10], sr=ANALYSIS_SR, hop_length=HOP)
    trim = int(EDGE_TRIM_SEC * ANALYSIS_SR / HOP)
    if onset_full.size <= 2 * trim + 8:
        return 0.0, 0.0, 0.0, 0.0
    onset_full = emphasis(onset_full[trim:-trim])
    onset_low = emphasis(onset_low[trim:-trim])
    # Le kick (bande basse) évite les pièges double-temps des hi-hats/shakers sur le spectre complet.
    low_base = _base_period_frames(onset_low)
    low_period = _select_best_harmonic_period(onset_low, low_base)
    _, _, low_conf, low_noise = fit_grid(onset_low, 0, low_period)
    if low_conf >= max(0.12, 1.3 * low_noise):
        period = fit_grid(onset_full, 0, low_period)[0]
    else:
        full_period = _select_best_harmonic_period(onset_full, _base_period_frames(onset_full))
        period = fit_grid(onset_full, 0, full_period)[0]
        low_period = full_period

    frames_per_sec = ANALYSIS_SR / HOP
    window = int(WINDOW_SEC * frames_per_sec)
    hop = int(WINDOW_HOP_SEC * frames_per_sec)
    clarity = [
        abs(_coherence(onset_full[start : start + window], period, start))
        for start in range(0, max(1, onset_full.size - window + 1), hop)
    ]
    spread = float(np.percentile(clarity, 90) - np.percentile(clarity, 10)) if clarity else 0.0
    # La grille de kick (basses) est la plus fiable ; repli sur tout le spectre sinon.
    grid_shift, tempo_gap, grid_ok = _grid_discontinuity(onset_low, low_period)
    if grid_ok == 0.0:
        grid_shift, tempo_gap, grid_ok = _grid_discontinuity(onset_full, period)
    return spread, grid_shift, tempo_gap, grid_ok


def _resample_to_analysis(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Rééchantillonne proprement un signal vers ANALYSIS_SR via filtre polyphase."""
    if sample_rate == 2 * ANALYSIS_SR:
        return resample_poly(signal, 1, 2, axis=-1).astype(np.float32)
    if sample_rate != ANALYSIS_SR:
        g = math.gcd(sample_rate, ANALYSIS_SR)
        return resample_poly(signal, ANALYSIS_SR // g, sample_rate // g, axis=-1).astype(np.float32)
    return signal.astype(np.float32, copy=False)


def _interior_excess_db(signal_22k: np.ndarray, low_hz: float, high_hz: float | None = None) -> float:
    """Mesure la hausse P90 intérieure (dB) face aux solo bords sur une bande fréquentielle."""
    if high_hz is None:
        band_filter = butter(4, low_hz, btype="low", fs=ANALYSIS_SR, output="sos")
    else:
        safe_hi = min(high_hz, 0.45 * ANALYSIS_SR)
        band_filter = butter(4, (low_hz, safe_hi), btype="bandpass", fs=ANALYSIS_SR, output="sos")
    band_db = _frame_rms_db(sosfilt(band_filter, signal_22k).astype(np.float32), ANALYSIS_SR, 1.0, 0.5)
    trim_frames = int(EDGE_TRIM_SEC / 0.5)
    if band_db.size > 2 * trim_frames + 2:
        band_db = band_db[trim_frames:-trim_frames]
    if band_db.size < 8:
        return 0.0
    smooth = np.convolve(band_db, np.ones(3) / 3.0, mode="valid")
    q = max(2, smooth.size // 4)
    p90_int = float(np.percentile(smooth[q:-q], 90))
    if p90_int <= -55.0:
        return 0.0
    solo_ref = float(max(np.median(smooth[:q]), np.median(smooth[-q:]), -55.0))
    return float(max(0.0, p90_int - solo_ref))


def _measure_hf_artefact_ratio(mono_native: np.ndarray, sample_rate: int) -> float:
    """Mesure l'excès relatif P90 intérieur vs bords dans la bande 10-16 kHz (signal >= 34 kHz)."""
    if sample_rate < 34000 or mono_native.size < sample_rate * 4:
        return 0.0
    high_hz = min(16000.0, 0.45 * sample_rate)
    if high_hz <= 10500.0:
        return 0.0
    hf_filter = butter(4, (10000.0, high_hz), btype="bandpass", fs=sample_rate, output="sos")
    hf_db = _frame_rms_db(sosfilt(hf_filter, mono_native).astype(np.float32), sample_rate, 1.0, 0.5)
    trim_frames = int(EDGE_TRIM_SEC / 0.5)
    if hf_db.size > 2 * trim_frames + 2:
        hf_db = hf_db[trim_frames:-trim_frames]
    if hf_db.size < 8:
        return 0.0
    hf_amp = np.power(10.0, hf_db / 20.0)
    q = max(2, hf_amp.size // 4)
    med_edge = float(max(np.median(hf_amp[:q]), np.median(hf_amp[-q:])))
    p90_int = float(np.percentile(hf_amp[q:-q], 90))
    return float(max(0.0, p90_int - med_edge) / (med_edge + 0.12))


def measure(
    audio: np.ndarray,
    sample_rate: int,
    *,
    other_a: np.ndarray | None = None,
    other_b: np.ndarray | None = None,
    other_gains: tuple[np.ndarray | float, np.ndarray | float] | None = None,
) -> dict[str, float]:
    """Mesures brutes (plus petit = meilleur) sur un signal stéréo mixé."""
    stereo = _as_stereo(audio)
    clip_fraction = float(np.mean(np.abs(stereo) >= 0.995))
    s0, s1 = _trim_bounds(stereo, sample_rate)
    stereo = stereo[:, s0:s1]
    hf_artefact_ratio = _measure_hf_artefact_ratio(np.mean(stereo, axis=0).astype(np.float32), sample_rate)
    stereo = _resample_to_analysis(stereo, sample_rate)
    mono = np.mean(stereo, axis=0).astype(np.float32)

    trim_frames = int(EDGE_TRIM_SEC / 0.5)
    total_db = _frame_rms_db(mono, ANALYSIS_SR, 1.0, 0.5)
    if total_db.size > 2 * trim_frames + 2:
        total_db = total_db[trim_frames:-trim_frames]
    edge = max(1, total_db.size // 4)
    interior = total_db[edge:-edge] if total_db.size > 2 * edge else total_db
    loudness_dev = float(
        max(np.percentile(total_db, 95) - np.median(total_db), np.median(interior) - np.min(interior))
    )

    bass_spike = _interior_excess_db(mono, 150.0)

    if other_a is not None and other_b is not None and other_gains is not None:
        oa_mono = np.mean(_as_stereo(other_a), axis=0)
        ob_mono = np.mean(_as_stereo(other_b), axis=0)
        ga_arr = np.asarray(other_gains[0], dtype=np.float32)
        gb_arr = np.asarray(other_gains[1], dtype=np.float32)
        end_idx = min(s1, oa_mono.size, ob_mono.size)
        if ga_arr.ndim > 0:
            end_idx = min(end_idx, ga_arr.size)
        if gb_arr.ndim > 0:
            end_idx = min(end_idx, gb_arr.size)
        if end_idx > s0:
            ga_slice: np.ndarray | float = ga_arr[s0:end_idx] if ga_arr.ndim > 0 else float(ga_arr)
            gb_slice: np.ndarray | float = gb_arr[s0:end_idx] if gb_arr.ndim > 0 else float(gb_arr)
            other_mix_native = (oa_mono[s0:end_idx] * ga_slice + ob_mono[s0:end_idx] * gb_slice).astype(np.float32)
            other_mix_22k = _resample_to_analysis(other_mix_native, sample_rate)
            other_clash_db = _interior_excess_db(other_mix_22k, 300.0, 3500.0)
        else:
            other_clash_db = _interior_excess_db(mono, 300.0, 3500.0)
    else:
        other_clash_db = _interior_excess_db(mono, 300.0, 3500.0)

    left, right = stereo[0], stereo[1]
    window = ANALYSIS_SR
    correlations: list[float] = []
    for start in range(0, max(1, left.size - window + 1), window):
        l_part = left[start : start + window].astype(np.float64)
        r_part = right[start : start + window].astype(np.float64)
        denom = float(np.sqrt(np.sum(l_part**2) * np.sum(r_part**2)))
        if denom > 1e-6:
            correlations.append(float(np.sum(l_part * r_part) / denom))
    phase_issue = max(0.0, -0.1 - float(np.percentile(correlations, 10))) if correlations else 0.0

    spread, grid_shift, tempo_gap, grid_ok = _rhythm_metrics(mono)
    return {
        "pulse_spread": spread,
        "grid_shift": grid_shift,
        "tempo_gap_pct": tempo_gap,
        "grid_evaluated": grid_ok,
        "bass_spike_db": max(0.0, bass_spike),
        "loudness_dev_db": loudness_dev,
        "other_clash_db": max(0.0, other_clash_db),
        "hf_artefact_ratio": max(0.0, hf_artefact_ratio),
        "clip_fraction": clip_fraction,
        "phase_issue": phase_issue,
    }


def _score(raw: float, limits: tuple[float, float]) -> float:
    tolerance, scale = limits
    return float(1.0 - np.clip((raw - tolerance) / max(scale, 1e-9), 0.0, 1.0))


class TransitionCritic:
    def __init__(self, profile: CriticProfile | None = None) -> None:
        self.profile = profile or CriticProfile()

    def score_raw(self, raw: dict[str, float]) -> CriticReport:
        limits = self.profile.limits
        rhythm_score = min(
            _score(raw["pulse_spread"], limits["pulse_spread"]),
            _score(raw["grid_shift"], limits["grid_shift"]),
            _score(raw["tempo_gap_pct"], limits["tempo_gap_pct"]),
        )
        if raw.get("grid_evaluated", 1.0) == 0.0:
            # Grille illisible : < 0.45 déclenche le repli court et < 0.65 bloque la validation sur ponts beatmatchés.
            rhythm_score = min(rhythm_score, 0.42)
        scores = {
            "rhythm": rhythm_score,
            "bass": _score(raw["bass_spike_db"], limits["bass_spike_db"]),
            "loudness": _score(raw["loudness_dev_db"], limits["loudness_dev_db"]),
            "clarity": min(
                _score(raw.get("other_clash_db", 0.0), limits.get("other_clash_db", PRIOR_PROFILE["other_clash_db"])),
                _score(
                    raw.get("hf_artefact_ratio", 0.0),
                    limits.get("hf_artefact_ratio", PRIOR_PROFILE["hf_artefact_ratio"]),
                ),
            ),
            "headroom": _score(raw["clip_fraction"], limits["clip_fraction"]),
            "stereo": _score(raw["phase_issue"], limits["phase_issue"]),
        }
        weighted = sum(WEIGHTS[key] * value for key, value in scores.items())
        # Un défaut grave ne doit pas être dilué par les autres axes.
        overall = 0.5 * min(scores.values()) + 0.5 * weighted
        return CriticReport(float(overall), scores, dict(raw), self.profile.source)

    def score(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        other_a: np.ndarray | None = None,
        other_b: np.ndarray | None = None,
        other_gains: tuple[np.ndarray | float, np.ndarray | float] | None = None,
    ) -> CriticReport:
        return self.score_raw(measure(audio, sample_rate, other_a=other_a, other_b=other_b, other_gains=other_gains))

    @staticmethod
    def load(path: Path) -> "TransitionCritic":
        if not path.is_file():
            return TransitionCritic()
        return TransitionCritic(CriticProfile.from_json(json.loads(path.read_text(encoding="utf-8"))))


def calibrate_profile(raw_measurements: list[dict[str, float]]) -> CriticProfile:
    """Tolérance = enveloppe observée sur des transitions humaines (P85 × 1.15).

    Ne descend jamais sous la moitié de l'a priori pour ne pas sur-pénaliser un bon
    mix quand les références sont peu nombreuses ou très propres.
    """
    if not raw_measurements:
        return CriticProfile()
    limits: dict[str, tuple[float, float]] = {}
    for key, (prior_tolerance, prior_scale) in PRIOR_PROFILE.items():
        if key in UNCALIBRATED:
            # Détection de grille trop peu fiable sur de la musique syncopée avec ~7
            # références : on garde l'a priori plutôt que d'élargir sur du bruit.
            limits[key] = (prior_tolerance, prior_scale)
            continue
        values = np.asarray([item.get(key, prior_tolerance) for item in raw_measurements], dtype=np.float64)
        observed = float(np.percentile(values, 85)) * 1.15
        limits[key] = (max(observed, prior_tolerance * 0.5), prior_scale)
    return CriticProfile(limits=limits, source="calibrated", references=len(raw_measurements))
