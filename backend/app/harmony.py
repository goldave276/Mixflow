"""Estimation tonale (roue de Camelot) et compatibilité harmonique entre deux fenêtres audio."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

# Profils de Krumhansl-Kessler (C = indice 0)
_MAJOR_PROFILE = np.asarray(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.asarray(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Correspondance pitch class (0=C .. 11=B) -> numéro Camelot (1..12)
# Majeur = B : C=8B, C#=3B, D=10B, D#=5B, E=12B, F=7B, F#=2B, G=9B, G#=4B, A=11B, A#=6B, B=1B
_MAJOR_CAMELOT = (8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1)
# Mineur = A : Am=8A (0=Cm -> 5A, A=9 -> 8A)
_MINOR_CAMELOT = (5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10)


def _mean_chroma(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    mono = np.mean(audio, axis=0).astype(np.float32) if audio.ndim == 2 else np.asarray(audio, dtype=np.float32)
    if mono.size < 2048:
        return np.ones(12, dtype=np.float64) / 12.0
    hp = butter(4, 120.0, btype="high", fs=sample_rate, output="sos")
    filtered = sosfilt(hp, mono).astype(np.float32)
    chroma = librosa.feature.chroma_stft(y=filtered, sr=sample_rate, n_fft=4096, hop_length=1024)
    vec = np.mean(chroma, axis=1).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else np.ones(12, dtype=np.float64) / np.sqrt(12.0)


def estimate_camelot(audio: np.ndarray, sample_rate: int) -> tuple[str, int, str, np.ndarray]:
    """Retourne `(code_camelot, numero_1_12, mode_'A'|'B', vecteur_chroma)`."""
    vec = _mean_chroma(audio, sample_rate)
    v_centered = vec - float(np.mean(vec))
    v_norm = float(np.linalg.norm(v_centered))
    best_corr = -2.0
    best_num = 8
    best_letter = "A"
    if v_norm > 1e-8:
        for pc in range(12):
            for prof, mapping, letter in (
                (_MAJOR_PROFILE, _MAJOR_CAMELOT, "B"),
                (_MINOR_PROFILE, _MINOR_CAMELOT, "A"),
            ):
                p_rot = np.roll(prof, pc)
                p_cent = p_rot - float(np.mean(p_rot))
                denom = v_norm * float(np.linalg.norm(p_cent))
                corr = float(np.dot(v_centered, p_cent) / denom) if denom > 1e-8 else 0.0
                if corr > best_corr:
                    best_corr = corr
                    best_num = mapping[pc]
                    best_letter = letter
    return f"{best_num}{best_letter}", best_num, best_letter, vec


def harmonic_compatibility(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sample_rate: int,
) -> tuple[float, str, str]:
    """Score `[0..1]` combinant distance Camelot et cosinus spectral chroma."""
    code_a, num_a, let_a, vec_a = estimate_camelot(audio_a, sample_rate)
    code_b, num_b, let_b, vec_b = estimate_camelot(audio_b, sample_rate)

    raw_dist = abs(num_a - num_b)
    wheel_dist = min(raw_dist, 12 - raw_dist)
    if wheel_dist == 0 and let_a == let_b:
        camelot_score = 1.0
    elif wheel_dist == 0 and let_a != let_b:
        camelot_score = 0.92  # Relative majeure/mineure
    elif wheel_dist == 1 and let_a == let_b:
        camelot_score = 0.88  # Quinte / quarte Camelot (±1)
    elif wheel_dist == 1 and let_a != let_b:
        camelot_score = 0.65
    elif wheel_dist == 2 and let_a == let_b:
        camelot_score = 0.58
    elif wheel_dist == 7 and let_a == let_b:
        camelot_score = 0.50  # Modulation tonique +1 demiton parfois énergétique
    else:
        camelot_score = max(0.05, 1.0 - 0.18 * wheel_dist)

    chroma_cos = float(np.clip(np.dot(vec_a, vec_b), 0.0, 1.0))
    score = float(np.clip(0.65 * camelot_score + 0.35 * chroma_cos, 0.0, 1.0))
    return score, code_a, code_b
