from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


class RenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackTiming:
    bpm: float
    beat_period_sec: float
    first_beat_sec: float
    duration_sec: float


@dataclass(frozen=True)
class PreviewReport:
    output_path: str
    bpm_a: float
    bpm_b: float
    stretch_rate_b: float
    transition_sec: float
    bars: int
    start_a_sec: float
    start_b_sec: float
    candidates_evaluated: int
    selected_profile: str
    transition_plan: dict[str, object] | None = None
    bridge_start_a_sec: float | None = None
    bridge_resume_b_sec: float | None = None
    bridge_duration_sec: float | None = None


@dataclass(frozen=True)
class TransitionCandidate:
    crossover_hz: float
    swap_center: float
    swap_width: float
    fade_shape: float
    mid_duck: float
    echo_send: float
    echo_delay_beats: float
    air_pocket: float
    filter_amount: float
    out_highpass_hz: float
    in_lowpass_hz: float
    loop_mix: float
    loop_beats: float
    lane_a: tuple[float, ...]
    lane_b: tuple[float, ...]
    gate_amount: float
    gate_beats: float
    gate_phase: float
    loop_anchor: float


def _decode_channels(
    path: Path,
    sample_rate: int,
    channels: int,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RenderError("ffmpeg est requis pour produire un preview audio")
    command = [ffmpeg, "-v", "error", "-i", str(path)]
    if start_sec > 0:
        command.extend(["-ss", f"{start_sec:.3f}"])
    if duration_sec is not None:
        command.extend(["-t", f"{max(0.1, duration_sec):.3f}"])
    command.extend(
        [
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    completed = subprocess.run(
        command,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RenderError(detail or f"Impossible de décoder {path.name}")
    samples = np.frombuffer(completed.stdout, dtype=np.float32)
    if samples.size < channels:
        raise RenderError(f"{path.name} ne contient pas de signal exploitable")
    if channels == 1:
        return np.ascontiguousarray(samples)
    usable = samples[: samples.size - (samples.size % channels)]
    return np.ascontiguousarray(usable.reshape(-1, channels).T)


def decode_stereo(path: Path, sample_rate: int) -> np.ndarray:
    return _decode_channels(path, sample_rate, 2)


def decode_mono(path: Path, sample_rate: int) -> np.ndarray:
    return _decode_channels(path, sample_rate, 1)


def decode_stereo_window(
    path: Path,
    sample_rate: int,
    start_sec: float,
    duration_sec: float,
) -> np.ndarray:
    return _decode_channels(path, sample_rate, 2, start_sec, duration_sec)


def analyze_timing(audio: np.ndarray, sample_rate: int) -> TrackTiming:
    mono = np.mean(audio, axis=0).astype(np.float32)
    onset = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=512)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset,
        sr=sample_rate,
        start_bpm=110,
        units="frames",
        hop_length=512,
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=512)
    beat_times = np.asarray(beat_times, dtype=np.float64)
    beat_diffs = np.diff(beat_times)
    beat_diffs = beat_diffs[(beat_diffs > 0.2) & (beat_diffs < 1.5)]
    if beat_diffs.size < 3:
        raise RenderError("Pas assez d'attaques détectées pour caler ce morceau")
    period = float(np.median(beat_diffs))
    bpm_from_grid = 60.0 / period
    tempo_array = np.asarray(tempo, dtype=np.float64).reshape(-1)
    bpm = float(tempo_array[0]) if tempo_array.size and tempo_array[0] > 0 else bpm_from_grid
    if abs(bpm - bpm_from_grid) / bpm_from_grid > 0.08:
        bpm = bpm_from_grid
    return TrackTiming(
        bpm=float(bpm),
        beat_period_sec=period,
        first_beat_sec=float(beat_times[0]),
        duration_sec=audio.shape[1] / sample_rate,
    )


def _slice_or_pad(audio: np.ndarray, start_sec: float, duration_sec: float, sample_rate: int) -> np.ndarray:
    start = max(0, int(round(start_sec * sample_rate)))
    length = max(1, int(round(duration_sec * sample_rate)))
    result = np.zeros((audio.shape[0], length), dtype=np.float32)
    available = audio[:, start : start + length]
    result[:, : available.shape[1]] = available
    return result


_FFMPEG_HAS_RUBBERBAND: bool | None = None


def _has_ffmpeg_rubberband() -> bool:
    global _FFMPEG_HAS_RUBBERBAND
    if _FFMPEG_HAS_RUBBERBAND is None:
        if shutil.which("ffmpeg") is None:
            _FFMPEG_HAS_RUBBERBAND = False
        else:
            res = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, check=False)
            _FFMPEG_HAS_RUBBERBAND = "rubberband" in (res.stdout + res.stderr)
    return _FFMPEG_HAS_RUBBERBAND


def _stretch_stereo(
    audio: np.ndarray,
    rate: float,
    sample_rate: int = 44100,
    *,
    threads: int = 4,
) -> np.ndarray:
    """Étire un signal stéréo via FFmpeg rubberband en pipe RAM `f32le` sans fichiers temporaires."""
    if abs(rate - 1.0) < 1e-4:
        return audio.copy()
    if (
        _has_ffmpeg_rubberband()
        and 0.5 <= rate <= 2.0
        and audio.ndim == 2
        and audio.shape[1] >= max(2048, sample_rate // 2)
        and float(np.max(np.abs(audio))) > 1e-6
    ):
        try:
            n_channels = audio.shape[0]
            raw_in = np.ascontiguousarray(audio.T, dtype="<f4").tobytes()
            res = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-threads",
                    str(max(1, int(threads))),
                    "-f",
                    "f32le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    str(n_channels),
                    "-i",
                    "pipe:0",
                    "-filter:a",
                    f"rubberband=tempo={rate:.6f}:transients=crisp:phase=laminar",
                    "-f",
                    "f32le",
                    "-c:a",
                    "pcm_f32le",
                    "pipe:1",
                ],
                input=raw_in,
                capture_output=True,
                check=False,
            )
            if res.returncode == 0 and len(res.stdout) >= n_channels * 4:
                samples = np.frombuffer(res.stdout, dtype="<f4")
                usable = samples.size - (samples.size % n_channels)
                if usable >= n_channels:
                    stretched = samples[:usable].reshape(-1, n_channels).T
                    return np.ascontiguousarray(stretched, dtype=np.float32)
        except OSError:
            pass
    channels = [librosa.effects.time_stretch(channel, rate=rate) for channel in audio]
    return np.asarray(channels, dtype=np.float32)


def _split_low(audio: np.ndarray, sample_rate: int, crossover_hz: float) -> tuple[np.ndarray, np.ndarray]:
    safe_crossover = min(crossover_hz, sample_rate * 0.45)
    low_filter = butter(4, safe_crossover, btype="low", fs=sample_rate, output="sos")
    low = sosfiltfilt(low_filter, audio, axis=-1).astype(np.float32)
    return low, audio - low


def _split_band(
    audio: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    safe_high = min(high_hz, sample_rate * 0.45)
    if safe_high <= low_hz:
        return np.zeros_like(audio), audio
    band_filter = butter(4, [low_hz, safe_high], btype="band", fs=sample_rate, output="sos")
    band = sosfiltfilt(band_filter, audio, axis=-1).astype(np.float32)
    return band, audio - band


def _filter_band(
    audio: np.ndarray,
    sample_rate: int,
    kind: str,
    cutoff_hz: float,
) -> np.ndarray:
    safe_cutoff = float(np.clip(cutoff_hz, 180, sample_rate * 0.44))
    coefficients = butter(4, safe_cutoff, btype=kind, fs=sample_rate, output="sos")
    return sosfiltfilt(coefficients, audio, axis=-1).astype(np.float32)


def _smoothstep(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _automation_lane(points: tuple[float, ...], progress: np.ndarray) -> np.ndarray:
    positions = np.linspace(0.0, 1.0, len(points), dtype=np.float32)
    return np.interp(progress, positions, np.asarray(points, dtype=np.float32)).astype(np.float32)


def _unit_interval(values: np.ndarray) -> np.ndarray:
    low = float(np.percentile(values, 10))
    high = float(np.percentile(values, 90))
    if high - low < 1e-8:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _find_entry_start(
    audio: np.ndarray,
    sample_rate: int,
    timing: TrackTiming,
    max_search_sec: float = 24.0,
) -> float:
    """Find a musical entry after the intro instead of always using beat one."""
    mono = np.mean(audio, axis=0).astype(np.float32)
    hop_length = 512
    onset = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop_length)
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=hop_length)[0]
    count = min(len(onset), len(rms))
    if count < 4:
        return timing.first_beat_sec
    times = librosa.frames_to_time(np.arange(count), sr=sample_rate, hop_length=hop_length)
    start_sec = timing.first_beat_sec + timing.beat_period_sec * 0.5
    end_sec = min(timing.duration_sec - timing.beat_period_sec * 2.0, start_sec + max_search_sec)
    eligible = (times >= start_sec) & (times <= max(start_sec, end_sec))
    if not np.any(eligible):
        return timing.first_beat_sec
    score = _unit_interval(onset[:count]) * 0.65 + _unit_interval(rms[:count]) * 0.35
    score[~eligible] = -1.0
    best_frame = int(np.argmax(score))
    candidate_sec = float(times[best_frame])
    beat_index = round((candidate_sec - timing.first_beat_sec) / timing.beat_period_sec)
    snapped = timing.first_beat_sec + max(0, beat_index) * timing.beat_period_sec
    return float(np.clip(snapped, timing.first_beat_sec, max(timing.first_beat_sec, end_sec)))


def _find_loop_anchors(
    audio: np.ndarray,
    sample_rate: int,
    beat_period_sec: float,
    loop_beats: float = 1.0,
) -> tuple[float, float]:
    """Return instrumental and phrase-rich local source positions for a loop."""
    total_samples = audio.shape[1]
    duration_sec = total_samples / sample_rate
    loop_sec = max(beat_period_sec * loop_beats, 0.2)
    if duration_sec <= loop_sec * 1.5:
        return 0.72, 0.72
    mono = np.mean(audio, axis=0).astype(np.float32)
    hop_length = 512
    onset = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop_length)
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=hop_length)[0]
    low, non_low = _split_low(audio, sample_rate, 170.0)
    mid, _ = _split_band(non_low, sample_rate, 250, 4200)
    low_energy = np.mean(low**2, axis=0)
    mid_energy = np.mean(mid**2, axis=0)
    starts = np.arange(duration_sec * 0.16, duration_sec * 0.76, beat_period_sec)
    records: list[tuple[float, float, float, float, float]] = []
    for start_sec in starts:
        start = max(0, int(round(start_sec * sample_rate)))
        end = min(total_samples, start + int(round(loop_sec * sample_rate)))
        if end - start < sample_rate * 0.15:
            continue
        frame_start = min(len(onset), max(0, int(round(start / hop_length))))
        frame_end = min(len(onset), max(frame_start + 1, int(round(end / hop_length))))
        segment_rms = rms[frame_start:min(frame_end, len(rms))]
        records.append(
            (
                float(start_sec / duration_sec),
                float(np.mean(onset[frame_start:frame_end])),
                float(np.mean(low_energy[start:end])),
                float(np.mean(mid_energy[start:end])),
                float(np.std(segment_rms) / (np.mean(segment_rms) + 1e-6)),
            )
        )
    if not records:
        return 0.72, 0.72
    values = np.asarray([record[1:] for record in records], dtype=np.float32)
    onset_score = _unit_interval(values[:, 0])
    low_score = _unit_interval(values[:, 1])
    mid_score = _unit_interval(values[:, 2])
    instability = _unit_interval(values[:, 3])
    instrumental_score = onset_score * 0.5 + low_score * 0.35 - mid_score * 0.35 - instability * 0.15
    phrase_score = onset_score * 0.5 + mid_score * 0.35 + low_score * 0.2 - instability * 0.15
    return (
        float(records[int(np.argmax(instrumental_score))][0]),
        float(records[int(np.argmax(phrase_score))][0]),
    )


def _echo_tail(
    signal: np.ndarray,
    sample_rate: int,
    delay_beats: float,
    beat_period_sec: float,
    send: float,
    progress: np.ndarray,
) -> np.ndarray:
    if send <= 0.001:
        return np.zeros_like(signal)
    delay = max(1, int(round(delay_beats * beat_period_sec * sample_rate)))
    echo = np.zeros_like(signal)
    for tap, feedback in enumerate((1.0, 0.58, 0.32), start=1):
        offset = delay * tap
        if offset >= signal.shape[1]:
            break
        echo[:, offset:] += signal[:, :-offset] * (send * feedback)
    return echo * np.asarray(progress**1.25, dtype=np.float32)


def _candidate_seed(window_a: np.ndarray, window_b: np.ndarray) -> int:
    signature = float(np.mean(np.abs(window_a)) + np.mean(np.abs(window_b)))
    return int(abs(signature) * 1_000_000) % (2**32)


def _build_candidates(
    window_a: np.ndarray,
    window_b: np.ndarray,
    sample_rate: int,
    crossover_hz: float,
    loop_anchors: tuple[float, float],
    candidate_count: int = 32,
) -> list[TransitionCandidate]:
    """Explore continuous gestures around this pair instead of named presets."""
    _, non_low_a = _split_low(window_a, sample_rate, crossover_hz)
    _, non_low_b = _split_low(window_b, sample_rate, crossover_hz)
    mid_a, _ = _split_band(non_low_a, sample_rate, 250, 4200)
    mid_b, _ = _split_band(non_low_b, sample_rate, 250, 4200)
    mid_energy_a = float(np.mean(mid_a**2))
    mid_energy_b = float(np.mean(mid_b**2))
    spectral_need = float(
        np.clip(abs(np.log((np.mean(np.abs(non_low_a)) + 1e-5) / (np.mean(np.abs(non_low_b)) + 1e-5))), 0, 1)
    )
    vocal_need = float(
        np.clip(
            min(mid_energy_a, mid_energy_b) / max(mid_energy_a, mid_energy_b, 1e-8) * 1.4,
            0,
            1,
        )
    )
    rng = np.random.default_rng(_candidate_seed(window_a, window_b))
    candidates = [
        TransitionCandidate(
            crossover_hz=float(crossover_hz),
            swap_center=0.5,
            swap_width=0.16,
            fade_shape=1.0,
            mid_duck=0.0,
            echo_send=0.0,
            echo_delay_beats=0.5,
            air_pocket=0.0,
            filter_amount=0.0,
            out_highpass_hz=2200,
            in_lowpass_hz=2200,
            loop_mix=0.0,
            loop_beats=0.5,
            lane_a=(1.0, 1.0, 0.96, 0.82, 0.62, 0.42, 0.25, 0.12, 0.0),
            lane_b=(0.0, 0.06, 0.14, 0.3, 0.52, 0.72, 0.86, 0.96, 1.0),
            gate_amount=0.0,
            gate_beats=0.5,
            gate_phase=0.0,
            loop_anchor=float(loop_anchors[0]),
        )
    ]
    for _ in range(max(0, candidate_count - 1)):
        # Les effets spatiaux ne sont pas un défaut esthétique à ajouter à
        # chaque paire : ils doivent répondre à une vraie différence de
        # spectre/voix. Le reste de la créativité vient des courbes, du
        # bass-swap, du loop et du gate.
        effect_need = np.clip(spectral_need * 0.62 + vocal_need * 0.28, 0, 1)
        lane_positions = np.linspace(0.0, 1.0, 9, dtype=np.float32)
        lane_a_base = np.linspace(1.0, 0.04, 9, dtype=np.float32)
        lane_b_base = np.linspace(0.0, 1.0, 9, dtype=np.float32)
        lane_bend = np.exp(-((lane_positions - rng.uniform(0.34, 0.68)) / 0.22) ** 2)
        lane_a_values = lane_a_base - rng.uniform(0.0, 0.24) * lane_bend
        lane_a_values += rng.normal(0.0, 0.1, 9)
        lane_b_values = lane_b_base + rng.uniform(0.0, 0.24) * lane_bend
        lane_b_values += rng.normal(0.0, 0.1, 9)
        lane_a_values[0], lane_a_values[-1] = 1.0, 0.0
        lane_b_values[0], lane_b_values[-1] = 0.0, 1.0
        candidates.append(
            TransitionCandidate(
                crossover_hz=float(np.clip(rng.normal(crossover_hz, 22), 120, 240)),
                swap_center=float(np.clip(rng.normal(0.46, 0.1), 0.28, 0.72)),
                swap_width=float(np.clip(rng.normal(0.14, 0.055), 0.06, 0.3)),
                fade_shape=float(np.clip(rng.normal(1.0, 0.28), 0.55, 1.7)),
                mid_duck=float(np.clip(rng.random() * 0.42 * vocal_need, 0, 0.42)),
                echo_send=float(np.clip((0.01 + rng.random() * 0.28) * effect_need, 0, 0.28)),
                echo_delay_beats=float(np.clip(rng.normal(0.5, 0.18), 0.25, 0.9)),
                air_pocket=float(np.clip(rng.random() * 0.25 * effect_need, 0, 0.25)),
                filter_amount=float(np.clip(rng.random() * 0.9 * effect_need, 0, 0.9)),
                out_highpass_hz=float(rng.uniform(1400, 5200)),
                in_lowpass_hz=float(rng.uniform(1000, 5200)),
                loop_mix=float(np.clip(rng.random() * 0.8 * effect_need, 0, 0.8)),
                loop_beats=float(np.clip(rng.normal(0.75, 0.35), 0.25, 2.0)),
                lane_a=tuple(np.clip(lane_a_values, 0.0, 1.0).tolist()),
                lane_b=tuple(np.clip(lane_b_values, 0.0, 1.0).tolist()),
                gate_amount=float(np.clip(rng.random() * 0.62 * effect_need, 0, 0.62)),
                gate_beats=float(np.clip(rng.normal(0.5, 0.18), 0.25, 1.0)),
                gate_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                loop_anchor=float(
                    np.clip(
                        rng.choice(loop_anchors) + rng.normal(0.0, 0.06),
                        0.12,
                        0.84,
                    )
                ),
            )
        )
    return candidates


def _render_candidate(
    window_a: np.ndarray,
    window_b: np.ndarray,
    candidate: TransitionCandidate,
    sample_rate: int,
    beat_period_sec: float,
) -> tuple[np.ndarray, dict[str, float]]:
    low_a, non_low_a = _split_low(window_a, sample_rate, candidate.crossover_hz)
    low_b, non_low_b = _split_low(window_b, sample_rate, candidate.crossover_hz)
    progress = np.linspace(0.0, 1.0, window_a.shape[1], endpoint=False, dtype=np.float32)
    lane_a = _automation_lane(candidate.lane_a, progress)
    lane_b = _automation_lane(candidate.lane_b, progress)
    fade_a = np.cos(progress * np.pi / 2.0) ** candidate.fade_shape
    fade_b = np.sin(progress * np.pi / 2.0) ** (2.0 - candidate.fade_shape)
    bass_swap = _smoothstep(
        (progress - candidate.swap_center) / max(candidate.swap_width, 0.02)
    )
    filter_out_curve = _smoothstep(
        (progress - (candidate.swap_center - 0.2)) / 0.28
    )
    filter_in_curve = 1.0 - _smoothstep(
        (progress - (candidate.swap_center - 0.18)) / 0.3
    )
    filtered_a = _filter_band(
        non_low_a,
        sample_rate,
        "highpass",
        candidate.out_highpass_hz,
    )
    filtered_b = _filter_band(
        non_low_b,
        sample_rate,
        "lowpass",
        candidate.in_lowpass_hz,
    )
    shaped_a = non_low_a * (1.0 - filter_out_curve * candidate.filter_amount) + filtered_a * (
        filter_out_curve * candidate.filter_amount
    )
    shaped_b = non_low_b * (1.0 - filter_in_curve * candidate.filter_amount) + filtered_b * (
        filter_in_curve * candidate.filter_amount
    )
    mid_a, air_a = _split_band(shaped_a, sample_rate, 250, 4200)
    mid_b, air_b = _split_band(shaped_b, sample_rate, 250, 4200)
    sample_positions = np.arange(window_a.shape[1], dtype=np.float32)
    gate_period = max(1.0, candidate.gate_beats * beat_period_sec * sample_rate)
    gate_wave = 0.5 + 0.5 * np.cos(
        2.0 * np.pi * sample_positions / gate_period + candidate.gate_phase
    )
    gate_shape = np.exp(-((progress - candidate.swap_center) / 0.24) ** 2)
    a_gate = 1.0 - candidate.gate_amount * gate_shape * (1.0 - gate_wave)
    gain_a = fade_a * lane_a * a_gate
    gain_b = fade_b * lane_b
    mid_duck_a = 1.0 - candidate.mid_duck * gain_b
    mid_duck_b = 1.0 - candidate.mid_duck * gain_a
    air_shape = 1.0 - candidate.air_pocket * np.exp(
        -((progress - candidate.swap_center) / 0.055) ** 2
    )
    out = (
        air_a * gain_a
        + air_b * gain_b
        + mid_a * gain_a * mid_duck_a
        + mid_b * gain_b * mid_duck_b
        + low_a * (1.0 - bass_swap) * gain_a
        + low_b * bass_swap * gain_b
    ).astype(np.float32)
    out += _echo_tail(
        non_low_a * gain_a,
        sample_rate,
        candidate.echo_delay_beats,
        beat_period_sec,
        candidate.echo_send,
        progress,
    )
    out *= air_shape
    loop_samples = max(1, int(round(candidate.loop_beats * beat_period_sec * sample_rate)))
    loop_samples = min(loop_samples, window_a.shape[1])
    loop_start = int(
        np.clip(
            candidate.loop_anchor * window_a.shape[1] - loop_samples / 2,
            0,
            max(0, window_a.shape[1] - loop_samples),
        )
    )
    loop_source = window_a[:, loop_start : loop_start + loop_samples]
    loop_audio = np.zeros_like(out)
    # Le loop doit être présent autour du point de bascule. L'ancienne
    # implémentation le plaçait à la position source de l'ancre (souvent vers
    # 70 % du morceau) alors que `loop_mix` était centré à 50 % de la
    # transition : elle pouvait donc créer un trou de niveau au milieu du
    # preview. On rejoue maintenant la source autour du centre de l'effet.
    loop_center = int(round(candidate.swap_center * window_a.shape[1]))
    loop_radius = max(loop_samples * 2, int(round(window_a.shape[1] * 0.16)))
    loop_begin = max(0, loop_center - loop_radius)
    loop_end = min(window_a.shape[1], loop_center + loop_radius)
    for index in range(loop_begin, loop_end):
        loop_audio[:, index] = loop_source[:, (index - loop_center) % loop_samples]
    loop_shape = np.exp(-((progress - candidate.swap_center) / 0.105) ** 2)
    loop_mix = loop_shape * candidate.loop_mix
    out = out * (1.0 - loop_mix) + loop_audio * loop_mix
    return out, {
        "bass_overlap": float(np.mean(np.abs(low_a * low_b) * fade_a * fade_b)),
        "mid_overlap": float(np.mean(np.abs(mid_a * mid_b) * fade_a * fade_b)),
        "peak": float(np.max(np.abs(out))),
    }


def _score_candidate(
    output: np.ndarray,
    metrics: dict[str, float],
    candidate: TransitionCandidate,
    window_a: np.ndarray,
    window_b: np.ndarray,
    sample_rate: int,
    preference_good_probability: float | None = None,
) -> float:
    rms = np.sqrt(np.mean(output**2, axis=0) + 1e-8)
    block = max(1, output.shape[1] // 16)
    loudness = np.asarray(
        [20 * np.log10(np.mean(rms[i : i + block]) + 1e-6) for i in range(0, output.shape[1], block)]
    )
    loudness_jumps = float(np.mean(np.abs(np.diff(loudness)))) if loudness.size > 1 else 0
    source_level = float(np.mean(np.abs(window_a)) + np.mean(np.abs(window_b))) / 2
    _, non_low_a = _split_low(window_a, sample_rate, 170.0)
    _, non_low_b = _split_low(window_b, sample_rate, 170.0)
    spectral_need = float(
        np.clip(
            abs(np.log((np.mean(np.abs(non_low_a)) + 1e-5) / (np.mean(np.abs(non_low_b)) + 1e-5))),
            0,
            1,
        )
    )
    echo_need = spectral_need
    gesture_fit = (
        candidate.echo_send * 0.18
        + candidate.air_pocket
        + candidate.mid_duck
        + candidate.filter_amount
        + candidate.loop_mix
        + candidate.gate_amount
    ) * min(source_level * 12, 1)
    lane_activity = float(
        np.mean(np.abs(np.diff(candidate.lane_a)))
        + np.mean(np.abs(np.diff(candidate.lane_b)))
    )
    overprocessing = (
        candidate.echo_send * candidate.echo_send * 0.8
        + candidate.air_pocket * 0.45
        + candidate.filter_amount * 0.08
        + candidate.loop_mix * 0.12
        + candidate.gate_amount * 0.16
    )
    learned_preference = float(np.clip(
        0.5 if preference_good_probability is None else preference_good_probability,
        0.0,
        1.0,
    ))
    gesture_amount = (
        candidate.echo_send
        + candidate.air_pocket
        + candidate.mid_duck
        + candidate.filter_amount
        + candidate.loop_mix
        + candidate.gate_amount
    )
    # Le modèle appris ne remplace pas l'audition DSP : il module seulement
    # l'appétit pour les gestes créatifs selon les retours good/bad de src.
    # Sans préférence suffisamment confiante, le crossfade neutre doit gagner
    # face aux effets aléatoires. C'était l'inverse auparavant : le score
    # récompensait la créativité même quand elle dégradait l'écoute.
    creative_permission = float(np.clip((learned_preference - 0.58) / 0.42, 0.0, 1.0))
    creative_fit = gesture_fit * creative_permission
    learned_gesture_bias = (learned_preference - 0.5) * gesture_amount * 4.0
    neutrality_penalty = gesture_amount * (4.5 - creative_permission * 2.0)
    echo_excess_penalty = candidate.echo_send * (7.0 + (1.0 - echo_need) * 18.0)
    return float(
        100
        - metrics["bass_overlap"] * 300
        - metrics["mid_overlap"] * 80
        - max(0.0, metrics["peak"] - 0.9) * 100
        - loudness_jumps * 2.4
        + creative_fit * 6
        + lane_activity * 2.5
        - overprocessing * 5
        - neutrality_penalty
        - echo_excess_penalty
        + learned_gesture_bias
    )


def _build_candidate_plan(
    candidate: TransitionCandidate,
    *,
    start_a_sec: float,
    start_b_sec: float,
    transition_sec: float,
    bars: int,
    stretch_rate: float,
    beat_period_sec: float,
    score: float,
    profile: str,
) -> dict[str, object]:
    """Expose the selected Python gesture as the canonical DJ plan.

    The renderer still owns the high-resolution DSP waveform. This compact
    action plan is the control-plane representation that the live player can
    execute later, so the browser does not need to invent a second decision.
    """
    progress_points = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    lane_a = _automation_lane(candidate.lane_a, progress_points)
    lane_b = _automation_lane(candidate.lane_b, progress_points)
    actions: list[dict[str, object]] = []

    for progress, lane_a_value, lane_b_value in zip(
        progress_points,
        lane_a,
        lane_b,
        strict=True,
    ):
        progress_value = float(progress)
        fade_a = float(np.cos(progress_value * np.pi / 2.0) ** candidate.fade_shape)
        fade_b = float(np.sin(progress_value * np.pi / 2.0) ** (2.0 - candidate.fade_shape))
        gain_a = float(np.clip(fade_a * float(lane_a_value), 0.0, 1.0))
        gain_b = float(np.clip(fade_b * float(lane_b_value), 0.0, 1.0))
        at_sec = round(start_a_sec + progress_value * transition_sec, 3)
        actions.append({"type": "set-gain", "deck": "A", "value": gain_a, "atSec": at_sec})
        actions.append({"type": "set-gain", "deck": "B", "value": gain_b, "atSec": at_sec})

        actions.append(
            {
                "type": "set-eq",
                "deck": "A",
                "lowDb": 0.0,
                "midDb": -round(candidate.mid_duck * gain_b * 6.0, 3),
                "highDb": 0.0,
                "atSec": at_sec,
            }
        )
        actions.append(
            {
                "type": "set-eq",
                "deck": "B",
                "lowDb": 0.0,
                "midDb": -round(candidate.mid_duck * gain_a * 6.0, 3),
                "highDb": 0.0,
                "atSec": at_sec,
            }
        )

        filter_progress = float(
            _smoothstep(
                np.asarray(
                    [(progress_value - (candidate.swap_center - 0.2)) / 0.28]
                )
            )[0]
        )
        incoming_filter_progress = float(
            1.0
            - _smoothstep(
                np.asarray(
                    [(progress_value - (candidate.swap_center - 0.18)) / 0.3]
                )
            )[0]
        )
        actions.append(
            {
                "type": "set-filter",
                "deck": "A",
                "mode": "highpass",
                "hz": round(
                    20.0
                    + filter_progress
                    * candidate.filter_amount
                    * (candidate.out_highpass_hz - 20.0),
                    3,
                ),
                "q": 0.707,
                "atSec": at_sec,
            }
        )
        actions.append(
            {
                "type": "set-filter",
                "deck": "B",
                "mode": "lowpass",
                "hz": round(
                    20000.0
                    - incoming_filter_progress
                    * candidate.filter_amount
                    * (20000.0 - candidate.in_lowpass_hz),
                    3,
                ),
                "q": 0.707,
                "atSec": at_sec,
            }
        )
        echo_envelope = float(
            np.exp(-((progress_value - candidate.swap_center) / 0.3) ** 2)
        )
        actions.append(
            {
                "type": "set-echo",
                "deck": "A",
                "send": round(candidate.echo_send * echo_envelope, 4),
                "delaySec": round(candidate.echo_delay_beats * beat_period_sec, 4),
                "atSec": at_sec,
            }
        )

    actions.append(
        {
            "type": "set-playback-rate",
            "deck": "B",
            "value": round(stretch_rate, 4),
            "atSec": round(start_a_sec, 3),
        }
    )
    actions.append(
        {
            "type": "set-playback-rate",
            "deck": "B",
            "value": 1.0,
            "atSec": round(start_a_sec + transition_sec * 0.94, 3),
        }
    )
    actions.append({"type": "start-deck", "deck": "B", "atSec": round(start_a_sec, 3)})

    confidence = float(np.clip((score + 20.0) / 120.0, 0.0, 1.0))
    strategy = "beatmatch_blend" if abs(stretch_rate - 1.0) <= 0.05 else "tempo_bridge"
    return {
        "schema": "mixflow.transition-plan.v1",
        "from_deck": "A",
        "to_deck": "B",
        "strategy": strategy,
        "bars": bars,
        "duration_sec": round(transition_sec, 3),
        "outgoing_start_sec": round(start_a_sec, 3),
        "incoming_start_sec": round(start_b_sec, 3),
        "target_playback_rate": round(stretch_rate, 4),
        "echo_delay_sec": round(candidate.echo_delay_beats * beat_period_sec, 4),
        "confidence": round(confidence, 4),
        "vocal_collision_probability": None,
        "reason": profile,
        "actions": actions,
    }


def _plan_curve(
    actions: list[dict],
    deck: str,
    action_type: str,
    field: str,
    relative_times: np.ndarray,
    start_sec: float,
    default: float,
) -> np.ndarray:
    points: list[tuple[float, float]] = []
    for action in actions:
        if action.get("type") != action_type or action.get("deck") != deck:
            continue
        at_sec = action.get("atSec")
        value = action.get(field)
        if not isinstance(at_sec, (int, float)) or not isinstance(value, (int, float)):
            continue
        points.append((float(at_sec) - start_sec, float(value)))
    if not points:
        return np.full_like(relative_times, default, dtype=np.float32)
    points.sort(key=lambda item: item[0])
    positions = np.asarray([item[0] for item in points], dtype=np.float32)
    values = np.asarray([item[1] for item in points], dtype=np.float32)
    return np.interp(relative_times, positions, values, left=values[0], right=values[-1]).astype(
        np.float32
    )


def _plan_filter_curves(
    actions: list[dict],
    deck: str,
    relative_times: np.ndarray,
    start_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    # `set-filter` peut changer de mode pendant la transition. On conserve une
    # enveloppe séparée par mode pour ne pas confondre un low-pass d'entrée
    # avec un high-pass de sortie.
    lowpass_points: list[tuple[float, float]] = []
    highpass_points: list[tuple[float, float]] = []
    for action in actions:
        if action.get("type") != "set-filter" or action.get("deck") != deck:
            continue
        at_sec = action.get("atSec")
        hz = action.get("hz")
        mode = action.get("mode")
        if not isinstance(at_sec, (int, float)) or not isinstance(hz, (int, float)):
            continue
        point = (float(at_sec) - start_sec, float(hz))
        if mode == "lowpass":
            lowpass_points.append(point)
        elif mode == "highpass":
            highpass_points.append(point)

    def interpolate(points: list[tuple[float, float]], default: float) -> np.ndarray:
        if not points:
            return np.full_like(relative_times, default, dtype=np.float32)
        points.sort(key=lambda item: item[0])
        positions = np.asarray([item[0] for item in points], dtype=np.float32)
        values = np.asarray([item[1] for item in points], dtype=np.float32)
        return np.interp(relative_times, positions, values, left=values[0], right=values[-1]).astype(
            np.float32
        )

    return interpolate(lowpass_points, 20_000.0), interpolate(highpass_points, 20.0)


def _render_transition_plan(
    window_a: np.ndarray,
    window_b: np.ndarray,
    transition_plan: dict[str, object],
    sample_rate: int,
    beat_period_sec: float,
    start_sec: float,
    duration_sec: float,
) -> tuple[np.ndarray, str]:
    raw_actions = transition_plan.get("actions")
    actions = raw_actions if isinstance(raw_actions, list) else []
    relative_times = np.linspace(
        0.0,
        max(0.01, duration_sec),
        window_a.shape[1],
        endpoint=False,
        dtype=np.float32,
    )
    progress = np.clip(relative_times / max(duration_sec, 1e-4), 0.0, 1.0)
    default_gain_a = np.cos(progress * np.pi / 2.0)
    default_gain_b = np.sin(progress * np.pi / 2.0)
    gain_a = np.clip(
        _plan_curve(actions, "A", "set-gain", "value", relative_times, start_sec, 1.0),
        0.0,
        1.25,
    )
    gain_b = np.clip(
        _plan_curve(actions, "B", "set-gain", "value", relative_times, start_sec, 0.0),
        0.0,
        1.25,
    )
    if not any(action.get("type") == "set-gain" for action in actions):
        gain_a = default_gain_a.astype(np.float32)
        gain_b = default_gain_b.astype(np.float32)

    def shaped_track(audio: np.ndarray, deck: str) -> np.ndarray:
        low, non_low = _split_low(audio, sample_rate, 170.0)
        mid, high = _split_band(non_low, sample_rate, 250.0, 4200.0)
        low_db = _plan_curve(actions, deck, "set-eq", "lowDb", relative_times, start_sec, 0.0)
        mid_db = _plan_curve(actions, deck, "set-eq", "midDb", relative_times, start_sec, 0.0)
        high_db = _plan_curve(actions, deck, "set-eq", "highDb", relative_times, start_sec, 0.0)
        lowpass_hz, highpass_hz = _plan_filter_curves(
            actions,
            deck,
            relative_times,
            start_sec,
        )
        # Approximation stable des filtres animés : les bandes restent
        # séparées, tandis que le plan contrôle leur ouverture progressivement.
        low_filter = np.clip(1.0 - (highpass_hz - 20.0) / 520.0, 0.0, 1.0)
        mid_filter = np.clip((lowpass_hz - 500.0) / 5200.0, 0.0, 1.0)
        high_filter = np.clip((lowpass_hz - 1800.0) / 8200.0, 0.0, 1.0)
        return (
            low * (10.0 ** (low_db / 20.0)) * low_filter
            + mid * (10.0 ** (mid_db / 20.0)) * mid_filter
            + high * (10.0 ** (high_db / 20.0)) * high_filter
        ).astype(np.float32)

    shaped_a = shaped_track(window_a, "A")
    shaped_b = shaped_track(window_b, "B")
    out = shaped_a * gain_a + shaped_b * gain_b

    echo_actions = [
        action
        for action in actions
        if action.get("type") == "set-echo" and action.get("deck") == "A"
    ]
    if echo_actions:
        echo_send = float(
            np.clip(
                max(
                    float(action.get("send", 0.0))
                    for action in echo_actions
                    if isinstance(action.get("send"), (int, float))
                ),
                0.0,
                0.35,
            )
        )
        delay_sec = next(
            (
                float(action["delaySec"])
                for action in echo_actions
                if isinstance(action.get("delaySec"), (int, float))
            ),
            beat_period_sec * 0.5,
        )
        out += _echo_tail(
            shaped_a * gain_a,
            sample_rate,
            delay_sec / max(beat_period_sec, 1e-4),
            beat_period_sec,
            echo_send,
            progress,
        )

    profile = (
        f"plan=v1; strategy={transition_plan.get('strategy', 'unknown')}; "
        f"actions={len(actions)}; confidence={transition_plan.get('confidence', 'n/a')}"
    )
    return out.astype(np.float32), profile


def render_preview(
    path_a: Path,
    path_b: Path,
    output_path: Path,
    bars: int = 16,
    sample_rate: int = 44100,
    max_stretch: float = 0.08,
    crossover_hz: float = 170.0,
    preference_good_probability: float | None = None,
    transition_plan: dict[str, object] | None = None,
) -> PreviewReport:
    if bars < 2:
        raise RenderError("Le preview doit durer au moins 2 mesures")
    # Les morceaux complets servent uniquement à trouver BPM/entrée. Ils sont
    # analysés en mono, puis libérés avant le rendu stéréo des fenêtres utiles.
    mono_a = decode_mono(path_a, sample_rate)
    mono_b = decode_mono(path_b, sample_rate)
    timing_a = analyze_timing(mono_a[np.newaxis, :], sample_rate)
    timing_b = analyze_timing(mono_b[np.newaxis, :], sample_rate)

    planned_bars = transition_plan.get("bars") if transition_plan else None
    effective_bars = (
        int(planned_bars)
        if isinstance(planned_bars, (int, float))
        else bars
    )
    effective_bars = int(np.clip(effective_bars, 2, 32))
    desired_rate = timing_a.bpm / timing_b.bpm
    planned_rate = transition_plan.get("target_playback_rate") if transition_plan else None
    stretch_rate = float(
        np.clip(
            planned_rate if isinstance(planned_rate, (int, float)) else desired_rate,
            1.0 - max_stretch,
            1.0 + max_stretch,
        )
    )
    planned_duration = transition_plan.get("duration_sec") if transition_plan else None
    transition_sec = (
        float(planned_duration)
        if isinstance(planned_duration, (int, float)) and planned_duration > 0
        else effective_bars * 4 * timing_a.beat_period_sec
    )
    source_b_sec = transition_sec * stretch_rate

    planned_start_a = transition_plan.get("outgoing_start_sec") if transition_plan else None
    fallback_start_a = max(0.0, timing_a.duration_sec - transition_sec)
    start_a = (
        float(
            np.clip(
                planned_start_a,
                0.0,
                max(0.0, timing_a.duration_sec - transition_sec),
            )
        )
        if isinstance(planned_start_a, (int, float))
        else fallback_start_a
    )
    planned_start_b = transition_plan.get("incoming_start_sec") if transition_plan else None
    fallback_start_b = _find_entry_start(mono_b[np.newaxis, :], sample_rate, timing_b)
    start_b = (
        float(
            np.clip(
                planned_start_b,
                0.0,
                max(0.0, timing_b.duration_sec - source_b_sec),
            )
        )
        if isinstance(planned_start_b, (int, float))
        else fallback_start_b
    )
    del mono_a, mono_b
    window_a = _slice_or_pad(
        decode_stereo_window(path_a, sample_rate, start_a, transition_sec),
        0,
        transition_sec,
        sample_rate,
    )
    source_b = _slice_or_pad(
        decode_stereo_window(path_b, sample_rate, start_b, source_b_sec),
        0,
        source_b_sec,
        sample_rate,
    )
    window_b = _stretch_stereo(source_b, stretch_rate, sample_rate=sample_rate)
    window_b = _slice_or_pad(window_b, 0, transition_sec, sample_rate)

    plan_profile: str | None = None
    generated_plan: dict[str, object] | None = None
    if transition_plan is not None:
        # Le plan provenant de src est l'autorité : Python rend ses actions
        # et ne choisit plus une seconde variante concurrente.
        out, plan_profile = _render_transition_plan(
            window_a,
            window_b,
            transition_plan,
            sample_rate,
            timing_a.beat_period_sec,
            start_a,
            transition_sec,
        )
        candidates_evaluated = 1
        score = 100.0
    else:
        loop_anchors = _find_loop_anchors(window_a, sample_rate, timing_a.beat_period_sec)
        candidates = _build_candidates(window_a, window_b, sample_rate, crossover_hz, loop_anchors)
        best_evaluation: tuple[float, TransitionCandidate, np.ndarray] | None = None
        for candidate in candidates:
            candidate_output, metrics = _render_candidate(
                window_a,
                window_b,
                candidate,
                sample_rate,
                timing_a.beat_period_sec,
            )
            candidate_score = _score_candidate(
                candidate_output,
                metrics,
                candidate,
                window_a,
                window_b,
                sample_rate,
                preference_good_probability,
            )
            if best_evaluation is None or candidate_score > best_evaluation[0]:
                # Ne garder qu'un rendu en mémoire évite d'accumuler 32 fenêtres
                # stéréo complètes sur les petites instances Render.
                best_evaluation = (candidate_score, candidate, candidate_output)
        if best_evaluation is None:
            raise RenderError("Aucun candidat de transition n'a pu être rendu")
        score, selected, out = best_evaluation
        candidates_evaluated = len(candidates)
        generated_plan = _build_candidate_plan(
            selected,
            start_a_sec=start_a,
            start_b_sec=start_b,
            transition_sec=transition_sec,
            bars=effective_bars,
            stretch_rate=stretch_rate,
            beat_period_sec=timing_a.beat_period_sec,
            score=score,
            profile=(
                f"score={score:.1f}; crossover={selected.crossover_hz:.0f}Hz; "
                f"swap={selected.swap_center:.2f}/{selected.swap_width:.2f}"
            ),
        )

    peak = float(np.max(np.abs(out)))
    if peak > 0.89:
        out *= np.float32(0.89 / peak)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, out.T, sample_rate, subtype="PCM_16")
    return PreviewReport(
        output_path=str(output_path),
        bpm_a=timing_a.bpm,
        bpm_b=timing_b.bpm,
        stretch_rate_b=stretch_rate,
        transition_sec=transition_sec,
        bars=effective_bars,
        start_a_sec=start_a,
        start_b_sec=start_b,
        candidates_evaluated=candidates_evaluated,
        selected_profile=(
            plan_profile
            if plan_profile is not None
            else (
                f"score={score:.1f}; crossover={selected.crossover_hz:.0f}Hz; "
                f"swap={selected.swap_center:.2f}/{selected.swap_width:.2f}; "
                f"fade={selected.fade_shape:.2f}; midDuck={selected.mid_duck:.2f}; "
                f"echo={selected.echo_send:.2f}@{selected.echo_delay_beats:.2f}beat; "
                f"air={selected.air_pocket:.2f}; filter={selected.filter_amount:.2f} "
                f"({selected.out_highpass_hz:.0f}Hz→{selected.in_lowpass_hz:.0f}Hz); "
                f"loop={selected.loop_mix:.2f}@{selected.loop_beats:.2f}beat; "
                f"loopSrc={selected.loop_anchor:.2f}; "
                f"gate={selected.gate_amount:.2f}@{selected.gate_beats:.2f}beat; "
                f"lanes={selected.lane_a[0]:.2f}→{selected.lane_a[-1]:.2f}/"
                f"{selected.lane_b[0]:.2f}→{selected.lane_b[-1]:.2f}; "
                f"learnedPreference={('n/a' if preference_good_probability is None else f'{preference_good_probability:.2f}')}; "
                "plan=local-search"
            )
        ),
        transition_plan=(
            transition_plan
            if transition_plan is not None
            else generated_plan
        ),
    )
