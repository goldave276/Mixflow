"""Banc d'essai de transitions : fenêtres alignées sur la grille + mixages de référence.

Sert deux usages :
1. fabriquer une transition « propre » et des variantes volontairement sabotées
   (décalage de beat, basses qui s'additionnent, trou, tempo non corrigé) pour
   vérifier que le critique les distingue ;
2. fournir les fenêtres alignées sur lesquelles le prototype stems travaille.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

import librosa
import numpy as np

from .critic import HOP, emphasis, fit_grid
from .renderer import (
    RenderError,
    _decode_channels,
    _slice_or_pad,
    _smoothstep,
    _split_low,
    _stretch_stereo,
    decode_stereo_window,
)

LAB_SR = 44100
BEAT_TRACK_SR = 22050
MAX_RATE_DEVIATION = 0.08


class LabError(RuntimeError):
    pass


@dataclass(frozen=True)
class PairWindows:
    sr: int
    period_a: float  # secondes par temps (grille de A)
    rate: float  # B est accéléré de ce facteur pour tomber sur la grille de A
    lead_beats: int
    trans_beats: int
    tail_beats: int
    a_raw: np.ndarray  # (2, lead+trans) temps, début sur un temps de A
    b_raw: np.ndarray  # (2, (trans+tail)*rate) vitesse native, début sur un temps de B
    a_start_sec: float
    b_start_sec: float

    def beat(self, beats: float) -> int:
        return int(round(beats * self.period_a * self.sr))

    @property
    def lead_n(self) -> int:
        return self.beat(self.lead_beats)

    @property
    def trans_n(self) -> int:
        return self.beat(self.trans_beats)

    @property
    def total_n(self) -> int:
        return self.beat(self.lead_beats + self.trans_beats + self.tail_beats)

    def stretch_b(self, audio: np.ndarray) -> np.ndarray:
        """Ramène un signal de B (vitesse native) sur la grille de A, aligné sur la transition."""
        stretched = _stretch_stereo(audio, self.rate)
        return _slice_or_pad(stretched, 0.0, (self.trans_beats + self.tail_beats) * self.period_a, self.sr)

    def place(self, a_audio: np.ndarray, b_stretched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Place A (depuis 0) et B (depuis le début de la transition) sur la même ligne de temps."""
        a_tl = np.zeros((2, self.total_n), dtype=np.float32)
        b_tl = np.zeros((2, self.total_n), dtype=np.float32)
        a_len = min(a_audio.shape[1], self.total_n)
        a_tl[:, :a_len] = a_audio[:, :a_len]
        b_len = min(b_stretched.shape[1], self.total_n - self.lead_n)
        b_tl[:, self.lead_n : self.lead_n + b_len] = b_stretched[:, :b_len]
        return a_tl, b_tl


def _beat_times(mono: np.ndarray, offset_sec: float) -> np.ndarray:
    _, frames = librosa.beat.beat_track(y=mono, sr=BEAT_TRACK_SR, start_bpm=110, units="frames")
    return librosa.frames_to_time(frames, sr=BEAT_TRACK_SR) + offset_sec


def _local_period(beats: np.ndarray, index: int, span: int = 8) -> float:
    window = beats[max(0, index - span) : index + span + 1]
    diffs = np.diff(window)
    diffs = diffs[(diffs > 0.25) & (diffs < 1.5)]
    if diffs.size < 3:
        raise LabError("Grille de beats instable")
    return float(np.median(diffs))


def _fit_region(mono: np.ndarray, start_sec: float, end_sec: float, base_period_sec: float) -> tuple[float, float]:
    """Grille fine (période, premier temps) d'une région : bien plus précise que le tempo de librosa.

    librosa quantifie le tempo (112,3 / 117,5 BPM...), ce qui cache de vrais écarts entre
    deux morceaux et produit des mix « propres » qui dérivent. On ajuste donc la période au
    1/4000e près sur la région réellement mixée. Si le spectre complet est brouillé par
    les voix/shakers, on tente la détection sur la bande basses/kick (`mel[:10]`).
    """
    end_sec = min(end_sec, mono.size / BEAT_TRACK_SR)
    segment = mono[int(start_sec * BEAT_TRACK_SR) : int(end_sec * BEAT_TRACK_SR)]
    if segment.size < 8 * BEAT_TRACK_SR:
        raise LabError("Région trop courte pour caler la grille")
    onset_full = emphasis(librosa.onset.onset_strength(y=segment, sr=BEAT_TRACK_SR, hop_length=HOP))
    base = base_period_sec * BEAT_TRACK_SR / HOP
    period, n0, confidence, noise = fit_grid(onset_full, 0, base)
    if confidence < max(0.12, 1.4 * noise):
        mel = librosa.feature.melspectrogram(
            y=segment, sr=BEAT_TRACK_SR, n_fft=1024, hop_length=HOP, n_mels=64, fmax=BEAT_TRACK_SR / 2
        )
        log_mel = librosa.power_to_db(mel, ref=1.0)
        onset_low = emphasis(librosa.onset.onset_strength(S=log_mel[:10], sr=BEAT_TRACK_SR, hop_length=HOP))
        low_period, low_n0, low_conf, low_noise = fit_grid(onset_low, 0, base)
        if low_conf > confidence:
            period, n0, confidence, noise = low_period, low_n0, low_conf, low_noise
    if confidence < max(0.12, 1.4 * noise) and segment.size > 40 * BEAT_TRACK_SR:
        # Si l'intro/outro calme dilue la grille, cible la tranche de 35 s la plus énergique.
        win = 35 * BEAT_TRACK_SR
        hop_samples = 5 * BEAT_TRACK_SR
        best_pos, best_rms = 0, -1.0
        for s in range(0, segment.size - win + 1, hop_samples):
            rms = float(np.mean(segment[s : s + win].astype(np.float64) ** 2))
            if rms > best_rms:
                best_rms, best_pos = rms, s
        sub = segment[best_pos : best_pos + win]
        sub_full = emphasis(librosa.onset.onset_strength(y=sub, sr=BEAT_TRACK_SR, hop_length=HOP))
        sub_p, sub_n0, sub_c, sub_noise = fit_grid(sub_full, 0, base)
        if sub_c < max(0.12, 1.4 * sub_noise):
            mel = librosa.feature.melspectrogram(
                y=sub, sr=BEAT_TRACK_SR, n_fft=1024, hop_length=HOP, n_mels=64, fmax=BEAT_TRACK_SR / 2
            )
            log_mel = librosa.power_to_db(mel, ref=1.0)
            sub_low = emphasis(librosa.onset.onset_strength(S=log_mel[:10], sr=BEAT_TRACK_SR, hop_length=HOP))
            lp, ln0, lc, lnoise = fit_grid(sub_low, 0, base)
            if lc > sub_c:
                sub_p, sub_n0, sub_c, sub_noise = lp, ln0, lc, lnoise
        if sub_c >= max(0.12, 1.4 * sub_noise):
            return sub_p * HOP / BEAT_TRACK_SR, start_sec + best_pos / BEAT_TRACK_SR + sub_n0 * HOP / BEAT_TRACK_SR
    if confidence < max(0.12, 1.4 * noise):
        raise LabError(f"Grille non fiable (confiance {confidence:.2f} / bruit {noise:.2f})")
    return period * HOP / BEAT_TRACK_SR, start_sec + n0 * HOP / BEAT_TRACK_SR


def _fit_region_candidates(
    mono: np.ndarray,
    start_sec: float,
    end_sec: float,
    primary_period: float,
    extra_periods: tuple[float, ...] = (),
) -> tuple[float, float]:
    """Tente la période principale puis ses harmoniques métriques (3:2, 2:3) si la grille échoue."""
    candidates = [primary_period, primary_period * 1.5, primary_period * (2.0 / 3.0), *extra_periods]
    first_error: LabError | None = None
    seen: list[float] = []
    for cand in candidates:
        if not (0.30 <= cand <= 1.05):
            continue
        if any(abs(cand - prev) < 0.01 for prev in seen):
            continue
        seen.append(cand)
        try:
            return _fit_region(mono, start_sec, end_sec, cand)
        except LabError as error:
            if first_error is None:
                first_error = error
    assert first_error is not None
    raise first_error


def _snap_downbeat(mono: np.ndarray, beat_zero_sec: float, period_sec: float, bars: int = 6) -> float:
    """Identifie le temps 1 de la mesure (phase 0..3) pour éviter les entrées à contre-mesure."""
    onset = emphasis(librosa.onset.onset_strength(y=mono, sr=BEAT_TRACK_SR, hop_length=HOP))
    phase_scores: list[float] = []
    for phase in range(4):
        total = 0.0
        count = 0
        for bar in range(bars):
            t = beat_zero_sec + (phase + bar * 4) * period_sec
            frame = int(round(t * BEAT_TRACK_SR / HOP))
            if 1 <= frame < onset.size - 1:
                total += float(np.max(onset[frame - 1 : frame + 2]))
                count += 1
        phase_scores.append(total / max(1, count))
    best_phase = int(np.argmax(phase_scores))
    return beat_zero_sec + best_phase * period_sec


def _window_rms(mono: np.ndarray, start_sec: float, duration_sec: float) -> float:
    s = max(0, int(start_sec * BEAT_TRACK_SR))
    e = min(mono.size, int((start_sec + duration_sec) * BEAT_TRACK_SR))
    if e <= s:
        return 0.0
    seg = mono[s:e].astype(np.float64)
    return float(np.sqrt(np.mean(seg * seg)))


def _find_groove_bar_entry(mono_b: np.ndarray, downbeat_b: float, period_b: float) -> float:
    """Première mesure de B où le groove soutenu (4 mesures) est installé."""
    bar_sec = 4.0 * period_b
    avail_sec = mono_b.size / BEAT_TRACK_SR
    max_sec = max(downbeat_b, avail_sec - 4.0 * bar_sec)
    bars: list[tuple[float, float]] = []
    pos = downbeat_b
    while pos <= max(downbeat_b, max_sec):
        win_sec = min(4.0 * bar_sec, max(2.0 * bar_sec, avail_sec - pos))
        bars.append((pos, _window_rms(mono_b, pos, win_sec)))
        pos += bar_sec
    if not bars:
        return downbeat_b
    peak = max(rms for _, rms in bars)
    for pos, rms in bars:
        if rms >= 0.72 * peak:
            return pos
    for pos, rms in bars:
        if rms >= 0.55 * peak:
            return pos
    return downbeat_b


def _probe_duration(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        val = float(res.stdout.strip())
        return val if val > 0 else None
    except ValueError:
        return None


def prepare_pair(
    path_a: Path,
    path_b: Path,
    *,
    bars: int = 8,
    lead_beats: int = 8,
    tail_beats: int = 8,
    sr: int = LAB_SR,
    allow_tempo_mismatch: bool = False,
) -> PairWindows:
    """Choisit la sortie active de A et l'entrée groove de B, alignées sur le temps 1 des mesures."""
    trans_beats = bars * 4
    try:
        probed_a = _probe_duration(path_a)
        if probed_a is not None and probed_a > 90.0:
            half_a = min(120.0, max(90.0, probed_a * 0.5))
            tail_start = max(0.0, probed_a - half_a)
            mono_a_tail = _decode_channels(path_a, BEAT_TRACK_SR, 1, tail_start, half_a)
            duration_a = tail_start + mono_a_tail.size / BEAT_TRACK_SR
            mono_a_offset = tail_start
        else:
            mono_a_tail = _decode_channels(path_a, BEAT_TRACK_SR, 1)
            duration_a = mono_a_tail.size / BEAT_TRACK_SR
            mono_a_offset = 0.0
        beats_a = _beat_times(mono_a_tail, mono_a_offset)
        probed_b = _probe_duration(path_b)
        half_b = min(120.0, max(75.0, probed_b * 0.5)) if probed_b is not None else 90.0
        mono_b = _decode_channels(path_b, BEAT_TRACK_SR, 1, 0.0, half_b)
        beats_b = _beat_times(mono_b, 0.0)
    except RenderError as error:
        raise LabError(str(error)) from error
    if beats_a.size < 24 or beats_b.size < 16:
        raise LabError("Pas assez de temps détectés")

    period_hint = _local_period(beats_a, max(8, beats_a.size - 16))
    # Ajuste finement la grille de A sur sa deuxième moitié puis cale sur le temps 1.
    tail_fit_start = max(mono_a_offset, duration_a - min(120.0, max(65.0, duration_a * 0.5)))
    period_a, beat0_a = _fit_region_candidates(
        mono_a_tail,
        tail_fit_start - mono_a_offset,
        (duration_a - 2.0) - mono_a_offset,
        period_hint,
    )
    beat0_a += mono_a_offset
    downbeat_a = _snap_downbeat(mono_a_tail, beat0_a - mono_a_offset, period_a) + mono_a_offset

    # Dernière mesure de A où l'énergie reste active (>= 45% du niveau du tail) avec place pour la transition.
    bar_sec_a = 4.0 * period_a
    needed_a = (trans_beats + 2) * period_a
    candidates_a: list[tuple[float, float]] = []
    pos = downbeat_a
    while pos + needed_a <= duration_a - 0.5:
        if pos - lead_beats * period_a >= 0.0:
            candidates_a.append(
                (pos, _window_rms(mono_a_tail, pos - mono_a_offset, trans_beats * period_a * 0.5))
            )
        pos += bar_sec_a
    if not candidates_a:
        raise LabError("Aucune sortie valide trouvée dans A")
    peak_a = max(rms for _, rms in candidates_a)
    exit_sec = candidates_a[-1][0]
    found_energetic = False
    for cand_pos, rms in reversed(candidates_a):
        if rms >= 0.62 * peak_a:
            exit_sec = cand_pos
            found_energetic = True
            break
    if not found_energetic:
        for cand_pos, rms in reversed(candidates_a):
            if rms >= 0.45 * peak_a:
                exit_sec = cand_pos
                break
    a_start = exit_sec - lead_beats * period_a

    # Grille de B, temps 1 de mesure, puis première mesure avec vrai groove.
    period_b_hint = _local_period(beats_b, 8)
    while period_b_hint / period_a > 2 ** 0.5:
        period_b_hint /= 2.0
    while period_b_hint / period_a < 2 ** -0.5:
        period_b_hint *= 2.0
    if abs(period_b_hint / period_a - 1.0) > MAX_RATE_DEVIATION + 0.03 and not allow_tempo_mismatch:
        raise LabError(f"Tempos incompatibles (rate {period_b_hint / period_a:.3f})")
    b_first = float(beats_b[0])
    b_fit_end = max(b_first + 20.0, mono_b.size / BEAT_TRACK_SR - 1.0)
    period_b, beat0_b = _fit_region_candidates(
        mono_b,
        b_first,
        b_fit_end,
        period_b_hint,
        extra_periods=(period_a,),
    )
    ratio = period_b / period_a
    if abs(ratio - 1.0) > MAX_RATE_DEVIATION:
        if not allow_tempo_mismatch:
            raise LabError(f"Tempos incompatibles (rate {ratio:.3f})")
        # Au-delà de ±12 %, on garde le tempo natif (1.0) pour éviter les artefacts de stretch.
        if abs(ratio - 1.0) > 0.12:
            ratio = 1.0
    downbeat_b = _snap_downbeat(mono_b, beat0_b, period_b)
    b_start = _find_groove_bar_entry(mono_b, downbeat_b, period_b)

    a_full = decode_stereo_window(path_a, sr, a_start, (lead_beats + trans_beats) * period_a)
    a_sliced = _slice_or_pad(a_full, 0.0, (lead_beats + trans_beats) * period_a, sr)
    b_native_sec = (trans_beats + tail_beats) * period_a * ratio
    b_raw = decode_stereo_window(path_b, sr, b_start, b_native_sec + 0.05)

    # Trim DJ progressif sur B : égalise la transition puis ramène en douceur vers 1.0 sur la queue.
    rms_a = float(np.sqrt(np.mean(a_sliced.astype(np.float64) ** 2)))
    rms_b = float(np.sqrt(np.mean(b_raw.astype(np.float64) ** 2)))
    if rms_a > 1e-4 and rms_b > 1e-4 and b_raw.shape[1] > 16:
        trim = float(np.clip(rms_a / rms_b, 0.75, 1.38))
        if abs(trim - 1.0) > 0.02:
            trans_samples = min(b_raw.shape[1], max(1, int(round(trans_beats * period_a * ratio * sr))))
            t_ramp = ramp(b_raw.shape[1], trans_samples, b_raw.shape[1])
            gain_env = (trim * (1.0 - t_ramp) + 1.0 * t_ramp).astype(np.float32)
            b_raw = (b_raw * gain_env[None, :]).astype(np.float32)
            peak_b = float(np.max(np.abs(b_raw)))
            if peak_b > 0.98:
                b_raw = (b_raw * np.float32(0.98 / peak_b)).astype(np.float32)

    return PairWindows(
        sr=sr,
        period_a=period_a,
        rate=ratio,
        lead_beats=lead_beats,
        trans_beats=trans_beats,
        tail_beats=tail_beats,
        a_raw=a_sliced,
        b_raw=b_raw,
        a_start_sec=a_start,
        b_start_sec=b_start,
    )


def ramp(total: int, start: int, end: int) -> np.ndarray:
    """Rampe lissée 0 -> 1 entre deux échantillons de la ligne de temps."""
    position = (np.arange(total, dtype=np.float32) - start) / max(1, end - start)
    return _smoothstep(position).astype(np.float32)


def shift(audio: np.ndarray, samples: int) -> np.ndarray:
    if samples == 0:
        return audio
    result = np.zeros_like(audio)
    if samples > 0:
        result[:, samples:] = audio[:, :-samples]
    else:
        result[:, :samples] = audio[:, -samples:]
    return result


def finalize(mix: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Réduit seulement si ça dépasse (jamais d'augmentation) : les écarts de volume restent audibles."""
    peak = float(np.max(np.abs(mix)))
    return (mix * (ceiling / peak)).astype(np.float32) if peak > ceiling else mix.astype(np.float32)


def mix_baseline(
    pair: PairWindows,
    *,
    b_offset_beats: float = 0.0,
    bass_swap: bool = True,
    gap: bool = False,
    stretch: bool = True,
) -> np.ndarray:
    """Transition stéréo classique : fondu equal-power + échange des basses au milieu."""
    b_audio = pair.stretch_b(pair.b_raw) if stretch else _slice_or_pad(
        pair.b_raw, 0.0, (pair.trans_beats + pair.tail_beats) * pair.period_a, pair.sr
    )
    a_tl, b_tl = pair.place(pair.a_raw, b_audio)
    b_tl = shift(b_tl, pair.beat(b_offset_beats))
    a_low, a_rest = _split_low(a_tl, pair.sr, 180.0)
    b_low, b_rest = _split_low(b_tl, pair.sr, 180.0)

    start, end = pair.lead_n, pair.lead_n + pair.trans_n
    fade = ramp(pair.total_n, start, end)
    gain_in, gain_out = np.sqrt(fade), np.sqrt(1.0 - fade)
    if bass_swap:
        mid = (start + end) // 2
        swap = ramp(pair.total_n, mid - pair.beat(0.5), mid + pair.beat(0.5))
        bass_in, bass_out = swap, 1.0 - swap
    else:
        index = np.arange(pair.total_n)
        bass_in = (index >= start).astype(np.float32)
        bass_out = (index <= end).astype(np.float32)
    mix = a_low * bass_out + a_rest * gain_out + b_low * bass_in + b_rest * gain_in
    if gap:
        centre = (start + end) // 2
        half = pair.beat(2)
        mix[:, centre - half : centre + half] = 0.0
    return finalize(mix)

