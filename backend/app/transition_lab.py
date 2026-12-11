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
from scipy.signal import butter, sosfilt

from .critic import HOP, _coherence, emphasis, fit_grid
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
    tempo_matched: bool = True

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
        stretched = _stretch_stereo(audio, self.rate, sample_rate=self.sr)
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
    """Première mesure de B avec groove percussif soutenu (remonte avant le drop si intro rythmée propre)."""
    bar_sec = 4.0 * period_b
    avail_sec = mono_b.size / BEAT_TRACK_SR
    max_sec = max(downbeat_b, avail_sec - 4.0 * bar_sec)
    hp_sos = butter(4, 180.0, btype="high", fs=BEAT_TRACK_SR, output="sos")
    mono_b_hp = sosfilt(hp_sos, mono_b).astype(np.float32)
    bars: list[tuple[float, float, float, float]] = []
    pos = downbeat_b
    while pos <= max(downbeat_b, max_sec):
        win_sec = min(4.0 * bar_sec, max(2.0 * bar_sec, avail_sec - pos))
        bar_rms = _window_rms(mono_b, pos, bar_sec)
        win_rms = _window_rms(mono_b, pos, win_sec)
        bar_hp = _window_rms(mono_b_hp, pos, bar_sec)
        bars.append((pos, bar_rms, win_rms, bar_hp))
        pos += bar_sec
    if not bars:
        return downbeat_b
    peak_bar = max(b for _, b, _, _ in bars)
    peak_win = max(w for _, _, w, _ in bars)
    drop_idx: int | None = None
    for idx, (_, bar_rms, win_rms, _) in enumerate(bars):
        if bar_rms >= 0.72 * peak_bar and win_rms >= 0.72 * peak_win:
            drop_idx = idx
            break
    if drop_idx is None:
        for idx, (_, bar_rms, win_rms, _) in enumerate(bars):
            if bar_rms >= 0.60 * peak_bar and win_rms >= 0.70 * peak_win:
                drop_idx = idx
                break
    if drop_idx is None:
        for pos, _, win_rms, _ in bars:
            if win_rms >= 0.72 * peak_win:
                return pos
        for pos, _, win_rms, _ in bars:
            if win_rms >= 0.55 * peak_win:
                return pos
        return downbeat_b

    # Si le morceau a déjà un groove batterie propre avant le drop (ex. intro DJ 4-8 mesures),
    # entrer avant le drop évite de tomber en plein milieu d'un refrain chanté.
    chosen_idx = drop_idx
    if drop_idx >= 4:
        drop_hp = max(bars[drop_idx][3], 1e-6)
        p_f = period_b * BEAT_TRACK_SR / HOP
        foreign = p_f * np.linspace(1.37, 1.45, 41)
        for step_back in range(1, min(9, drop_idx + 1)):
            idx = drop_idx - step_back
            cand_pos, _, _, cand_hp = bars[idx]
            if cand_hp < 0.35 * drop_hp:
                break
            s_i = max(0, int(cand_pos * BEAT_TRACK_SR))
            e_i = min(mono_b.size, int((cand_pos + 4.0 * bar_sec) * BEAT_TRACK_SR))
            if e_i - s_i < int(2.0 * bar_sec * BEAT_TRACK_SR):
                break
            mel = librosa.power_to_db(
                librosa.feature.melspectrogram(y=mono_b[s_i:e_i], sr=BEAT_TRACK_SR, n_fft=1024, hop_length=HOP, n_mels=64),
                ref=1.0,
            )
            o_f = emphasis(librosa.onset.onset_strength(S=mel, sr=BEAT_TRACK_SR, hop_length=HOP))
            coh = abs(_coherence(o_f, p_f, 0))
            noise = max(abs(_coherence(o_f, float(fp), 0)) for fp in foreign)
            if coh / max(noise, 1e-4) < 1.1:
                break
            chosen_idx = idx
    return bars[chosen_idx][0]


def _resolve_adaptive_bars(
    requested_bars: int,
    duration_a: float,
    duration_b: float,
    period_a: float,
    period_b: float,
    lead_beats: int,
    tail_beats: int,
) -> int:
    """Adapte le nombre de mesures demandé aux longueurs réelles de A et B (2 à 64 mesures)."""
    target = max(2, min(64, int(requested_bars)))
    # Ne descend jamais sous le demandé si la paire dispose d'assez de matière utile.
    for cand in range(target, 1, -2):
        if cand > 4 and cand % 4 != 0:
            continue
        trans_beats = cand * 4
        need_a = (lead_beats + trans_beats + 2) * period_a
        need_b = (trans_beats + tail_beats + 4) * period_b
        if need_a <= duration_a * 0.78 and need_b <= duration_b * 0.82:
            return cand
    # Dernier repli si les titres sont très courts (ex. extraits de test).
    for cand in (8, 4, 2):
        if cand <= target:
            trans_beats = cand * 4
            if (lead_beats + trans_beats + 2) * period_a < duration_a and (trans_beats + tail_beats) * period_b < duration_b:
                return cand
    return max(2, min(target, 2))


def _relock_local_grid(
    mono: np.ndarray,
    target_sec: float,
    period_hint: float,
    *,
    win_start_sec: float,
    win_end_sec: float,
    offset_sec: float = 0.0,
) -> tuple[float, float]:
    """Recale finement période et phase de beat sur la fenêtre exacte de la transition."""
    avail_end = offset_sec + mono.size / BEAT_TRACK_SR
    s = max(0.0, win_start_sec - offset_sec)
    e = min(mono.size / BEAT_TRACK_SR, max(s + 10.0, win_end_sec - offset_sec))
    if e - s < 10.0 or win_end_sec > avail_end:
        return period_hint, target_sec
    try:
        loc_period, loc_n0 = _fit_region(mono, s, e, period_hint)
    except LabError:
        return period_hint, target_sec
    if abs(loc_period / max(period_hint, 1e-4) - 1.0) > 0.04:
        return period_hint, target_sec
    # Sur fenêtre longue (>= 24 s), vérifier la stabilité entre 1re et 2e moitié.
    if e - s >= 24.0:
        mid = 0.5 * (s + e)
        try:
            p_early, _ = _fit_region(mono, s, mid, loc_period)
            p_late, _ = _fit_region(mono, mid, e, loc_period)
            if (
                abs(p_early / loc_period - 1.0) <= 0.025
                and abs(p_late / loc_period - 1.0) <= 0.025
            ):
                loc_period = 0.5 * loc_period + 0.25 * p_early + 0.25 * p_late
        except LabError:
            pass
    abs_n0 = loc_n0 + offset_sec
    snapped = abs_n0 + round((target_sec - abs_n0) / loc_period) * loc_period
    return loc_period, max(0.0, snapped)


def _align_b_phase_to_a(
    mono_a: np.ndarray,
    exit_sec: float,
    a_offset: float,
    period_a: float,
    mono_b: np.ndarray,
    b_start: float,
    period_b: float,
    trans_beats: int,
) -> float:
    """Aligne finement la phase sous-beat de B sur A par corrélation temporelle multi-bandes."""
    dur_a = trans_beats * period_a
    dur_b = trans_beats * period_b
    a_s = max(0, int(round((exit_sec - a_offset) * BEAT_TRACK_SR)))
    a_e = min(mono_a.size, int(round((exit_sec - a_offset + dur_a) * BEAT_TRACK_SR)))
    pad_sec = 0.60 * period_b
    b_win_start = max(0.0, b_start - pad_sec)
    b_s = int(round(b_win_start * BEAT_TRACK_SR))
    b_e = min(mono_b.size, int(round((b_start + dur_b + pad_sec) * BEAT_TRACK_SR)))
    if a_e - a_s < 4 * BEAT_TRACK_SR or b_e - b_s < 4 * BEAT_TRACK_SR:
        return b_start

    hop = HOP  # Cohérent avec critic.py (512 à 22 050 Hz)
    mel_a = librosa.power_to_db(
        librosa.feature.melspectrogram(y=mono_a[a_s:a_e], sr=BEAT_TRACK_SR, n_fft=1024, hop_length=hop, n_mels=64),
        ref=1.0,
    )
    oa_low = librosa.onset.onset_strength(S=mel_a[:10], sr=BEAT_TRACK_SR, hop_length=hop)
    oa_full = librosa.onset.onset_strength(S=mel_a, sr=BEAT_TRACK_SR, hop_length=hop)

    mel_b = librosa.power_to_db(
        librosa.feature.melspectrogram(y=mono_b[b_s:b_e], sr=BEAT_TRACK_SR, n_fft=1024, hop_length=hop, n_mels=64),
        ref=1.0,
    )
    ob_low = librosa.onset.onset_strength(S=mel_b[:10], sr=BEAT_TRACK_SR, hop_length=hop)
    ob_full = librosa.onset.onset_strength(S=mel_b, sr=BEAT_TRACK_SR, hop_length=hop)

    rate = period_b / max(period_a, 1e-4)
    # Ramène les enveloppes de B sur la cadence temporelle de A pour comparer battement à battement.
    if abs(rate - 1.0) > 1e-3:
        target_len = max(16, int(round(ob_low.size / rate)))
        src_x = np.linspace(0.0, 1.0, ob_low.size)
        dst_x = np.linspace(0.0, 1.0, target_len)
        ob_low = np.interp(dst_x, src_x, ob_low)
        ob_full = np.interp(dst_x, src_x, ob_full)

    anchor_b_frames = int(round((b_start - b_win_start) * BEAT_TRACK_SR / (hop * rate)))
    max_shift = max(1, int(round(0.50 * period_a * BEAT_TRACK_SR / hop)))
    raw_band_scores: list[tuple[int, float, float]] = []
    for delta in range(-max_shift, max_shift + 1):
        start_b = anchor_b_frames + delta
        if start_b < 0:
            continue
        length = min(oa_low.size, ob_low.size - start_b)
        if length < max(16, oa_low.size // 2):
            continue
        al, bl = oa_low[:length], ob_low[start_b : start_b + length]
        af, bf = oa_full[:length], ob_full[start_b : start_b + length]
        nl = float(np.linalg.norm(al) * np.linalg.norm(bl))
        nf = float(np.linalg.norm(af) * np.linalg.norm(bf))
        c_low = float(np.dot(al, bl) / nl) if nl > 1e-8 else 0.0
        c_full = float(np.dot(af, bf) / nf) if nf > 1e-8 else 0.0
        raw_band_scores.append((delta, c_low, c_full))
    if not raw_band_scores:
        return b_start

    scores = [(delta, 0.45 * cl + 0.55 * cf) for delta, cl, cf in raw_band_scores]
    score_map = dict(scores)
    best_delta, best_score = max(scores, key=lambda item: item[1])
    zero_score = score_map.get(0, 0.0)
    med_score = float(np.median([s for _, s in scores]))
    if best_score < 0.25 or (best_score < zero_score + 0.03 and best_score < med_score * 1.15):
        return b_start

    refined_delta = float(best_delta)
    if (best_delta - 1) in score_map and (best_delta + 1) in score_map:
        s_left = score_map[best_delta - 1]
        s_mid = best_score
        s_right = score_map[best_delta + 1]
        denom = s_left - 2.0 * s_mid + s_right
        if abs(denom) > 1e-8 and denom < 0:
            refined_delta += float(np.clip(0.5 * (s_left - s_right) / denom, -0.5, 0.5))

    shift_sec = refined_delta * hop * rate / BEAT_TRACK_SR
    return max(0.0, b_start + shift_sec)


def _refine_b_start_after_stretch(
    path_b: Path,
    sr: int,
    a_sliced: np.ndarray,
    b_raw: np.ndarray,
    lead_beats: int,
    trans_beats: int,
    period_a: float,
    ratio: float,
    b_start: float,
    b_native_sec: float,
) -> tuple[float, np.ndarray]:
    """Calage fin post-stretch sur les transitoires basses (kick/basse) et la phase des temps."""
    lead_n = int(round(lead_beats * period_a * sr))
    trans_n = int(round(trans_beats * period_a * sr))
    a_win = a_sliced[:, lead_n : lead_n + trans_n]
    b_stretched = _stretch_stereo(b_raw, ratio, sample_rate=sr)
    n = min(a_win.shape[1], b_stretched.shape[1])
    if n < 4 * sr:
        return b_start, b_raw
    ma = np.mean(a_win[:, :n], axis=0).astype(np.float32)
    mb = np.mean(b_stretched[:, :n], axis=0).astype(np.float32)
    sos_low = butter(4, 180.0, btype="low", fs=sr, output="sos")
    ma_low = sosfilt(sos_low, ma).astype(np.float32)
    mb_low = sosfilt(sos_low, mb).astype(np.float32)
    hop = 512
    oa_low = librosa.onset.onset_strength(y=ma_low, sr=sr, hop_length=hop, n_fft=2048)
    ob_low = librosa.onset.onset_strength(y=mb_low, sr=sr, hop_length=hop, n_fft=2048)
    oa_full = librosa.onset.onset_strength(y=ma, sr=sr, hop_length=hop, n_fft=2048)
    ob_full = librosa.onset.onset_strength(y=mb, sr=sr, hop_length=hop, n_fft=2048)
    m = min(oa_low.size, ob_low.size, oa_full.size, ob_full.size)
    max_lag = max(1, int(round(0.50 * period_a * sr / hop)))
    if m <= max_lag + 8:
        return b_start, b_raw

    lag_scores: dict[int, float] = {}
    for lag in range(-max_lag, max_lag + 1):
        ul = oa_low[lag:m] if lag >= 0 else oa_low[: m + lag]
        vl = ob_low[: m - lag] if lag >= 0 else ob_low[-lag:m]
        uf = oa_full[lag:m] if lag >= 0 else oa_full[: m + lag]
        vf = ob_full[: m - lag] if lag >= 0 else ob_full[-lag:m]
        dl = float(np.linalg.norm(ul) * np.linalg.norm(vl))
        df = float(np.linalg.norm(uf) * np.linalg.norm(vf))
        cl = float(np.dot(ul, vl) / dl) if dl > 1e-8 else 0.0
        cf = float(np.dot(uf, vf) / df) if df > 1e-8 else 0.0
        lag_scores[lag] = 0.65 * cl + 0.35 * cf

    best_lag, best_corr = max(lag_scores.items(), key=lambda item: item[1])
    corr_zero = lag_scores.get(0, 0.0)
    shift_sec: float | None = None
    _, ba = librosa.beat.beat_track(y=ma, sr=sr, start_bpm=60.0 / period_a, units="time")
    _, bb = librosa.beat.beat_track(y=mb, sr=sr, start_bpm=60.0 / period_a, units="time")
    if ba.size >= 4 and bb.size >= 4:
        # Verrouillage de phase circulaire (mod period_a) sur la grille réelle de A (évite de coller sur un contretemps).
        signed_diffs = [
            ((b - a + 0.5 * period_a) % period_a) - 0.5 * period_a
            for b in bb[:16]
            for a in ba[:16]
            if abs(b - a) < 0.55 * period_a
        ]
        if signed_diffs:
            med_phase = float(np.median(signed_diffs))
            if 0.012 <= abs(med_phase) <= 0.48 * period_a:
                shift_sec = med_phase * ratio
    if shift_sec is None and abs(best_lag) >= 1 and best_corr >= 0.25 and best_corr >= corr_zero + 0.04:
        # Micro-calage fin borné à ±30 ms si la grille beat_track est déjà alignée.
        cand_shift = -float(best_lag) * (hop / float(sr)) * ratio
        if abs(cand_shift) <= 0.035:
            shift_sec = cand_shift

    if shift_sec is None or abs(shift_sec) < 0.008:
        return b_start, b_raw

    new_b_start = max(0.0, b_start + shift_sec)
    new_b_raw = decode_stereo_window(path_b, sr, new_b_start, b_native_sec + 0.05)
    return new_b_start, new_b_raw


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


def select_structural_exit_a(
    candidates_a: list[tuple[float, float, float, float]],
    peak_a: float,
) -> float:
    """Radar Étage 1 : choisit la sortie de A la plus judicieuse sans couper avant un climax."""
    if not candidates_a:
        raise LabError("Aucune sortie valide trouvée dans A")
    best_pos = candidates_a[-1][0]
    best_score = -1e9
    total = len(candidates_a)
    for idx, (cand_pos, rms_early, rms_late, rms_end) in enumerate(candidates_a):
        if rms_early < 0.45 * peak_a:
            continue
        future_peaks = [c[1] for c in candidates_a[idx + 1 : idx + 4]]
        upcoming_climax = max(future_peaks) if future_peaks else 0.0
        # Pénaliser si un gros climax arrive juste après la coupe.
        climax_penalty = max(0.0, (upcoming_climax - rms_early * 1.15) / max(peak_a, 1e-6)) * 0.85
        # Favoriser les zones avec corps et clarté dans le dernier tiers utile sans outro morte.
        progress_bonus = 0.18 * (idx / max(1, total - 1))
        energetic = (
            rms_early >= 0.58 * peak_a
            and rms_late >= max(0.38 * peak_a, 0.65 * rms_early)
            and rms_end >= max(0.35 * peak_a, 0.55 * rms_early)
        )
        score = (
            (rms_early + 0.7 * rms_late + 0.5 * rms_end) / max(peak_a, 1e-6)
            + (0.35 if energetic else 0.0)
            + progress_bonus
            - climax_penalty
        )
        if score > best_score:
            best_score = score
            best_pos = cand_pos
    return best_pos


def prepare_pair(
    path_a: Path,
    path_b: Path,
    *,
    bars: int = 20,
    lead_beats: int = 8,
    tail_beats: int = 8,
    sr: int = LAB_SR,
    allow_tempo_mismatch: bool = False,
) -> PairWindows:
    """Choisit la sortie active de A et l'entrée groove de B, alignées sur le temps 1 des mesures."""
    decode_budget = min(160.0, max(90.0, (bars * 4 + lead_beats + tail_beats) * 0.75 + 25.0))
    try:
        probed_a = _probe_duration(path_a)
        if probed_a is not None and probed_a > decode_budget:
            half_a = min(160.0, max(decode_budget, probed_a * 0.60))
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
        half_b = min(160.0, max(decode_budget, probed_b * 0.55)) if probed_b is not None else decode_budget
        mono_b = _decode_channels(path_b, BEAT_TRACK_SR, 1, 0.0, half_b)
        beats_b = _beat_times(mono_b, 0.0)
    except RenderError as error:
        raise LabError(str(error)) from error
    if beats_a.size < 24 or beats_b.size < 16:
        raise LabError("Pas assez de temps détectés")

    period_hint = _local_period(beats_a, min(max(8, beats_a.size // 2), max(8, beats_a.size - 12)), span=16)
    # Ajuste finement la grille de A sur sa deuxième moitié puis cale sur le temps 1.
    tail_fit_start = max(mono_a_offset, duration_a - min(150.0, max(75.0, duration_a * 0.55)))
    period_a, beat0_a = _fit_region_candidates(
        mono_a_tail,
        tail_fit_start - mono_a_offset,
        (duration_a - 2.0) - mono_a_offset,
        period_hint,
    )
    beat0_a += mono_a_offset
    downbeat_a = _snap_downbeat(mono_a_tail, beat0_a - mono_a_offset, period_a) + mono_a_offset

    # Estimer la période de B avant de fixer le budget adaptatif de mesures (4..36).
    period_b_hint = _local_period(beats_b, 8)
    while period_b_hint / period_a > 2 ** 0.5:
        period_b_hint /= 2.0
    while period_b_hint / period_a < 2 ** -0.5:
        period_b_hint *= 2.0
    if abs(period_b_hint / period_a - 1.0) > MAX_RATE_DEVIATION + 0.03 and not allow_tempo_mismatch:
        raise LabError(f"Tempos incompatibles (rate {period_b_hint / period_a:.3f})")

    total_b_sec = probed_b if probed_b is not None else (mono_b.size / BEAT_TRACK_SR)
    # Si les tempos dépassent ±12 %, éviter une longue superposition non-beatmatchée : passer en relais court (4 mesures).
    hint_mismatch = abs(period_b_hint / period_a - 1.0) > 0.12
    requested_bars = min(bars, 4) if hint_mismatch else bars
    effective_bars = _resolve_adaptive_bars(
        requested_bars,
        duration_a,
        total_b_sec,
        period_a,
        period_b_hint,
        lead_beats,
        tail_beats,
    )
    trans_beats = effective_bars * 4

    # Dernière mesure de A où l'énergie équilibrée (corps + clarté percussive > 180 Hz) reste active :
    # permet d'utiliser les outros DJ percussifs propres même quand la sous-basse coupe avant la fin.
    hp_sos_a = butter(4, 180.0, btype="high", fs=BEAT_TRACK_SR, output="sos")
    mono_a_hp = sosfilt(hp_sos_a, mono_a_tail).astype(np.float32)
    bar_sec_a = 4.0 * period_a
    trans_sec_a = trans_beats * period_a
    needed_a = (trans_beats + 2) * period_a
    candidates_a: list[tuple[float, float, float, float]] = []
    pos = downbeat_a
    while pos + needed_a <= duration_a - 0.5:
        if pos - lead_beats * period_a >= 0.0:
            r_early = _window_rms(mono_a_tail, pos - mono_a_offset, trans_sec_a * 0.5)
            h_early = _window_rms(mono_a_hp, pos - mono_a_offset, trans_sec_a * 0.5) * 2.2
            r_late = _window_rms(mono_a_tail, (pos - mono_a_offset) + trans_sec_a * 0.45, trans_sec_a * 0.45)
            h_late = _window_rms(mono_a_hp, (pos - mono_a_offset) + trans_sec_a * 0.45, trans_sec_a * 0.45) * 2.2
            r_end = _window_rms(mono_a_tail, (pos - mono_a_offset) + trans_sec_a * 0.70, trans_sec_a * 0.30)
            h_end = _window_rms(mono_a_hp, (pos - mono_a_offset) + trans_sec_a * 0.70, trans_sec_a * 0.30) * 2.2
            candidates_a.append((
                pos,
                0.45 * r_early + 0.55 * h_early,
                0.45 * r_late + 0.55 * h_late,
                0.45 * r_end + 0.55 * h_end,
            ))
        pos += bar_sec_a
    if not candidates_a:
        raise LabError("Aucune sortie valide trouvée dans A")
    peak_a = max(early for _, early, _, _ in candidates_a)
    exit_sec = select_structural_exit_a(candidates_a, peak_a)
    period_a, exit_sec = _relock_local_grid(
        mono_a_tail,
        exit_sec,
        period_a,
        win_start_sec=exit_sec - max(4.0, lead_beats * period_a),
        win_end_sec=exit_sec + trans_beats * period_a,
        offset_sec=mono_a_offset,
    )
    a_start = max(0.0, exit_sec - lead_beats * period_a)

    # Grille de B, temps 1 de mesure, puis première mesure avec vrai groove.
    b_first = float(beats_b[0])
    b_fit_end = max(b_first + 20.0, mono_b.size / BEAT_TRACK_SR - 1.0)
    period_b, beat0_b = _fit_region_candidates(
        mono_b,
        b_first,
        b_fit_end,
        period_b_hint,
        extra_periods=(period_a,),
    )
    downbeat_b = _snap_downbeat(mono_b, beat0_b, period_b)
    b_start = _find_groove_bar_entry(mono_b, downbeat_b, period_b)
    needed_b_end = b_start + (trans_beats + tail_beats) * period_b + 4.0
    if needed_b_end > mono_b.size / BEAT_TRACK_SR:
        cap_b = min(probed_b, needed_b_end) if probed_b is not None else needed_b_end
        if cap_b > mono_b.size / BEAT_TRACK_SR + 0.5:
            mono_b = _decode_channels(path_b, BEAT_TRACK_SR, 1, 0.0, cap_b)
    period_b, b_start = _relock_local_grid(
        mono_b,
        b_start,
        period_b,
        win_start_sec=b_start,
        win_end_sec=b_start + (trans_beats + tail_beats) * period_b,
        offset_sec=0.0,
    )
    ratio = period_b / period_a
    tempo_matched = True
    if abs(ratio - 1.0) > MAX_RATE_DEVIATION:
        if not allow_tempo_mismatch:
            raise LabError(f"Tempos incompatibles (rate {ratio:.3f})")
        # Au-delà de ±8 %, on garde le tempo natif (1.0) et on bascule en relais Open-Format court (<= 4 mesures).
        ratio = 1.0
        tempo_matched = False
        trans_beats = min(trans_beats, 16)
    else:
        b_start = _align_b_phase_to_a(
            mono_a_tail,
            exit_sec,
            mono_a_offset,
            period_a,
            mono_b,
            b_start,
            period_b,
            trans_beats,
        )

    a_full = decode_stereo_window(path_a, sr, a_start, (lead_beats + trans_beats) * period_a)
    a_sliced = _slice_or_pad(a_full, 0.0, (lead_beats + trans_beats) * period_a, sr)
    b_native_sec = (trans_beats + tail_beats) * period_a * ratio
    b_raw = decode_stereo_window(path_b, sr, b_start, b_native_sec + 0.05)
    if tempo_matched and trans_beats >= 16:
        # Vérifie le tempo réel sur la fenêtre de transition pour éviter toute dérive BPM en sortie.
        lead_n_chk = int(round(lead_beats * period_a * sr))
        trans_n_chk = int(round(trans_beats * period_a * sr))
        ma_chk = np.mean(a_sliced[:, lead_n_chk : lead_n_chk + trans_n_chk], axis=0).astype(np.float32)
        mb_chk = np.mean(b_raw[:, : min(b_raw.shape[1], int(round(trans_n_chk * ratio)))], axis=0).astype(np.float32)
        if ma_chk.size >= 4 * sr and mb_chk.size >= 4 * sr:
            _, ba_chk = librosa.beat.beat_track(y=ma_chk, sr=sr, start_bpm=60.0 / period_a, units="time")
            _, bb_chk = librosa.beat.beat_track(y=mb_chk, sr=sr, start_bpm=60.0 / (period_a * ratio), units="time")
            if ba_chk.size >= 8 and bb_chk.size >= 8:
                p_a_win = float(np.median(np.diff(ba_chk)))
                p_b_win = float(np.median(np.diff(bb_chk)))
                if p_a_win > 0.25 and p_b_win > 0.25:
                    win_ratio = p_b_win / p_a_win
                    if abs(win_ratio - ratio) >= 0.004 and abs(win_ratio - 1.0) <= MAX_RATE_DEVIATION + 0.02:
                        ratio = win_ratio
                        b_native_sec = (trans_beats + tail_beats) * period_a * ratio
                        b_raw = decode_stereo_window(path_b, sr, b_start, b_native_sec + 0.05)
    if tempo_matched:
        b_start, b_raw = _refine_b_start_after_stretch(
            path_b, sr, a_sliced, b_raw, lead_beats, trans_beats, period_a, ratio, b_start, b_native_sec
        )

    # Équilibrage DJ bidirectionnel sur les zones actives (évite qu'un morceau A trop compressé écrase B).
    trans_samples = min(b_raw.shape[1], max(1, int(round(trans_beats * period_a * ratio * sr))))
    a_active_end = max(1, int(round(a_sliced.shape[1] * 0.65)))
    a_active = a_sliced[:, :a_active_end]
    b_entry_start = min(b_raw.shape[1] // 8, trans_samples // 6)
    b_entry = b_raw[:, b_entry_start:trans_samples] if trans_samples > b_entry_start + 16 else b_raw[:, :trans_samples]
    hp_sos = butter(4, 180.0, btype="high", fs=sr, output="sos")

    def _perceptual_rms(seg: np.ndarray) -> float:
        if seg.shape[1] < 16:
            return 0.0
        full = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        high = float(np.sqrt(np.mean(sosfilt(hp_sos, seg, axis=-1).astype(np.float64) ** 2)))
        return 0.55 * full + 0.45 * high

    rms_a = _perceptual_rms(a_active)
    rms_b = _perceptual_rms(b_entry)
    if rms_a > 1e-4 and rms_b > 1e-4 and b_raw.shape[1] > 16:
        # Pont live : A doit entrer à 1.0x (0 dB de saut au début du pont) et B doit
        # ressortir à 1.0x (0 dB de saut à la reprise sur le lecteur HTML5), tout en tenant
        # le niveau équilibré sur l'intégralité de la transition + début de queue.
        target_b_gain = 1.0
        if rms_a > rms_b * 1.04:
            max_boost = 1.62
            desired = rms_a / rms_b
            target_b_gain = float(np.clip(desired, 1.0, max_boost))
            if desired > max_boost and a_sliced.shape[1] > lead_beats * period_a * sr + 16:
                lead_samples = max(0, int(round(lead_beats * period_a * sr)))
                taper_end = float(np.clip((rms_b * max_boost) / rms_a, 0.78, 1.0))
                a_ramp = ramp(a_sliced.shape[1], lead_samples, a_sliced.shape[1])
                a_env = (1.0 - a_ramp + taper_end * a_ramp).astype(np.float32)
                a_sliced = (a_sliced * a_env[None, :]).astype(np.float32)
        elif rms_b > rms_a * 1.04:
            target_b_gain = float(np.clip(rms_a / rms_b, 0.72, 1.0))
        if abs(target_b_gain - 1.0) > 0.02:
            tail_samples = max(0, b_raw.shape[1] - trans_samples)
            taper_start = min(b_raw.shape[1] - 1, trans_samples + int(round(0.35 * tail_samples)))
            t_ramp = ramp(b_raw.shape[1], taper_start, b_raw.shape[1])
            gain_env = (target_b_gain * (1.0 - t_ramp) + 1.0 * t_ramp).astype(np.float32)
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
        tempo_matched=tempo_matched,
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
    """Limiteur doux au-dessus de 0.88 + plafond strict pour éviter tout clipping."""
    out = mix.astype(np.float32, copy=True)
    knee = 0.88
    peak = float(np.max(np.abs(out)))
    if peak > knee:
        headroom = max(1e-4, ceiling - knee)
        above = np.abs(out) > knee
        excess = (np.abs(out[above]) - knee) / headroom
        out[above] = np.sign(out[above]) * (knee + headroom * np.tanh(excess))
    peak_after = float(np.max(np.abs(out)))
    return (out * (ceiling / peak_after)).astype(np.float32) if peak_after > ceiling else out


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

