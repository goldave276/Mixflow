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
    "clip_fraction": (0.0002, 0.002),
    "phase_issue": (0.0, 0.5),
}

UNCALIBRATED = frozenset({"grid_shift", "tempo_gap_pct"})

WEIGHTS: dict[str, float] = {
    "rhythm": 0.30,
    "bass": 0.25,
    "loudness": 0.25,
    "headroom": 0.10,
    "stereo": 0.10,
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


def _trim_silence(stereo: np.ndarray, sample_rate: int, floor_db: float = -60.0) -> np.ndarray:
    """Retire le silence numérique en tête/queue (padding conteneur), pas les trous internes."""
    mono = np.mean(stereo, axis=0)
    frame = max(1, int(0.1 * sample_rate))
    count = mono.size // frame
    if count < 3:
        return stereo
    energy = np.mean(mono[: count * frame].reshape(count, frame) ** 2, axis=1)
    audible = np.where(10.0 * np.log10(energy + 1e-12) > floor_db)[0]
    if audible.size == 0:
        return stereo
    return stereo[:, audible[0] * frame : (audible[-1] + 1) * frame]


def _coherence(weights: np.ndarray, period: float, offset: int = 0) -> complex:
    index = np.arange(weights.size, dtype=np.float64) + offset
    total = float(np.sum(weights))
    if total <= 1e-9:
        return 0j
    return complex(np.sum(weights * np.exp(-2j * np.pi * index / period)) / total)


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
    best_period, best_value = base_period, 0j
    for period in candidates:
        value = _coherence(onset, float(period), offset)
        if abs(value) > abs(best_value):
            best_period, best_value = float(period), value
    n0 = (-float(np.angle(best_value)) * best_period / (2.0 * np.pi)) % best_period
    foreign = base_period * np.linspace(1.37, 1.45, 81)
    noise = max(abs(_coherence(onset, float(period), offset)) for period in foreign)
    return best_period, n0, float(abs(best_value)), float(noise)


def _grid_discontinuity(onset: np.ndarray, base_period: float) -> tuple[float, float, float]:
    """Compare la grille de beats en tête (morceau A) et en queue (morceau B).

    Une grille unique ajustée sur tout le clip absorberait un décalage en glissant de
    tempo ; on ajuste donc chaque côté séparément, puis on compare au centre.
    Retourne (décalage de grille en temps, écart de tempo en %, grille évaluable 0/1).
    """
    size = onset.size
    third = size // 3
    if third < int(3 * ANALYSIS_SR / HOP):
        return 0.0, 0.0, 0.0
    period_h, n0_h, conf_h, noise_h = fit_grid(onset[:third], 0, base_period)
    tail_offset = size - third
    period_t, n0_t, conf_t, noise_t = fit_grid(onset[tail_offset:], tail_offset, base_period)
    if conf_h < max(0.12, 1.4 * noise_h) or conf_t < max(0.12, 1.4 * noise_t):
        return 0.0, 0.0, 0.0
    middle = size / 2.0
    beat_h = n0_h + round((middle - n0_h) / period_h) * period_h
    beat_t = n0_t + round((middle - n0_t) / period_t) * period_t
    mean_period = 0.5 * (period_h + period_t)
    delta = (beat_h - beat_t) / mean_period
    delta = (delta + 0.5) % 1.0 - 0.5
    tempo_gap = abs(period_h - period_t) / mean_period * 100.0
    return float(abs(delta)), float(tempo_gap), 1.0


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
    base_period = _base_period_frames(onset_full)
    period = fit_grid(onset_full, 0, base_period)[0]

    frames_per_sec = ANALYSIS_SR / HOP
    window = int(WINDOW_SEC * frames_per_sec)
    hop = int(WINDOW_HOP_SEC * frames_per_sec)
    clarity = [
        abs(_coherence(onset_full[start : start + window], period, start))
        for start in range(0, max(1, onset_full.size - window + 1), hop)
    ]
    spread = float(np.percentile(clarity, 90) - np.percentile(clarity, 10)) if clarity else 0.0
    # La grille de kick (basses) est la plus fiable ; repli sur tout le spectre sinon.
    grid_shift, tempo_gap, grid_ok = _grid_discontinuity(onset_low, base_period)
    if grid_ok == 0.0:
        grid_shift, tempo_gap, grid_ok = _grid_discontinuity(onset_full, base_period)
    return spread, grid_shift, tempo_gap, grid_ok


def measure(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Mesures brutes (plus petit = meilleur) sur un signal stéréo mixé."""
    stereo = _as_stereo(audio)
    clip_fraction = float(np.mean(np.abs(stereo) >= 0.995))
    stereo = _trim_silence(stereo, sample_rate)
    if sample_rate == 2 * ANALYSIS_SR:
        stereo = resample_poly(stereo, 1, 2, axis=-1).astype(np.float32)
    elif sample_rate != ANALYSIS_SR:
        stereo = np.stack(
            [librosa.resample(channel, orig_sr=sample_rate, target_sr=ANALYSIS_SR) for channel in stereo]
        ).astype(np.float32)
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

    low_filter = butter(4, 150.0, btype="low", fs=ANALYSIS_SR, output="sos")
    bass_db = _frame_rms_db(sosfilt(low_filter, mono).astype(np.float32), ANALYSIS_SR, 1.0, 0.5)
    if bass_db.size > 2 * trim_frames + 2:
        bass_db = bass_db[trim_frames:-trim_frames]
    if bass_db.size >= 8:
        smooth = np.convolve(bass_db, np.ones(3) / 3.0, mode="valid")
        q = max(2, smooth.size // 4)
        solo_ref = float(max(np.median(smooth[:q]), np.median(smooth[-q:])))
        bass_spike = float(max(0.0, np.max(smooth[q:-q]) - solo_ref))
    else:
        bass_spike = 0.0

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
        scores = {
            "rhythm": min(
                _score(raw["pulse_spread"], limits["pulse_spread"]),
                _score(raw["grid_shift"], limits["grid_shift"]),
                _score(raw["tempo_gap_pct"], limits["tempo_gap_pct"]),
            ),
            "bass": _score(raw["bass_spike_db"], limits["bass_spike_db"]),
            "loudness": _score(raw["loudness_dev_db"], limits["loudness_dev_db"]),
            "headroom": _score(raw["clip_fraction"], limits["clip_fraction"]),
            "stereo": _score(raw["phase_issue"], limits["phase_issue"]),
        }
        weighted = sum(WEIGHTS[key] * value for key, value in scores.items())
        # Un défaut grave ne doit pas être dilué par les autres axes.
        overall = 0.5 * min(scores.values()) + 0.5 * weighted
        return CriticReport(float(overall), scores, dict(raw), self.profile.source)

    def score(self, audio: np.ndarray, sample_rate: int) -> CriticReport:
        return self.score_raw(measure(audio, sample_rate))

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
        values = np.asarray([item[key] for item in raw_measurements], dtype=np.float64)
        observed = float(np.percentile(values, 85)) * 1.15
        limits[key] = (max(observed, prior_tolerance * 0.5), prior_scale)
    return CriticProfile(limits=limits, source="calibrated", references=len(raw_measurements))
