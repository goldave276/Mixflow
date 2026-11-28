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


def decode_stereo(path: Path, sample_rate: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RenderError("ffmpeg est requis pour produire un preview audio")
    completed = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RenderError(detail or f"Impossible de décoder {path.name}")
    samples = np.frombuffer(completed.stdout, dtype=np.float32)
    if samples.size < 2:
        raise RenderError(f"{path.name} ne contient pas de signal exploitable")
    return np.ascontiguousarray(samples.reshape(-1, 2).T)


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


def _stretch_stereo(audio: np.ndarray, rate: float) -> np.ndarray:
    if abs(rate - 1.0) < 1e-4:
        return audio.copy()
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
        )
    ]
    for _ in range(max(0, candidate_count - 1)):
        effect_need = np.clip(0.2 + spectral_need * 0.55 + vocal_need * 0.3, 0, 1)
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
                echo_send=float(np.clip((0.04 + rng.random() * 0.46) * effect_need, 0, 0.5)),
                echo_delay_beats=float(np.clip(rng.normal(0.5, 0.18), 0.25, 0.9)),
                air_pocket=float(np.clip(rng.random() * 0.25 * effect_need, 0, 0.25)),
                filter_amount=float(np.clip(rng.random() * 0.9 * effect_need, 0, 0.9)),
                out_highpass_hz=float(rng.uniform(1400, 5200)),
                in_lowpass_hz=float(rng.uniform(1000, 5200)),
                loop_mix=float(np.clip(rng.random() * 0.8 * effect_need, 0, 0.8)),
                loop_beats=float(np.clip(rng.normal(0.5, 0.18), 0.25, 1.0)),
                lane_a=tuple(np.clip(lane_a_values, 0.0, 1.0).tolist()),
                lane_b=tuple(np.clip(lane_b_values, 0.0, 1.0).tolist()),
                gate_amount=float(np.clip(rng.random() * 0.62 * effect_need, 0, 0.62)),
                gate_beats=float(np.clip(rng.normal(0.5, 0.18), 0.25, 1.0)),
                gate_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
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
    loop_source = window_a[:, -loop_samples:]
    loop_start = int(candidate.swap_center * window_a.shape[1] - loop_samples / 2)
    loop_audio = np.zeros_like(out)
    for index in range(window_a.shape[1]):
        if 0 <= index - loop_start < window_a.shape[1] * 0.34:
            loop_audio[:, index] = loop_source[:, (index - loop_start) % loop_samples]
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
) -> float:
    rms = np.sqrt(np.mean(output**2, axis=0) + 1e-8)
    block = max(1, output.shape[1] // 16)
    loudness = np.asarray(
        [20 * np.log10(np.mean(rms[i : i + block]) + 1e-6) for i in range(0, output.shape[1], block)]
    )
    loudness_jumps = float(np.mean(np.abs(np.diff(loudness)))) if loudness.size > 1 else 0
    source_level = float(np.mean(np.abs(window_a)) + np.mean(np.abs(window_b))) / 2
    creative_fit = (
        candidate.echo_send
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
        candidate.echo_send * candidate.echo_send
        + candidate.air_pocket * 0.45
        + candidate.filter_amount * 0.08
        + candidate.loop_mix * 0.12
        + candidate.gate_amount * 0.16
    )
    return float(
        100
        - metrics["bass_overlap"] * 300
        - metrics["mid_overlap"] * 80
        - max(0.0, metrics["peak"] - 0.9) * 100
        - loudness_jumps * 2.4
        + creative_fit * 14
        + lane_activity * 2.5
        - overprocessing * 5
    )


def render_preview(
    path_a: Path,
    path_b: Path,
    output_path: Path,
    bars: int = 16,
    sample_rate: int = 44100,
    max_stretch: float = 0.08,
    crossover_hz: float = 170.0,
) -> PreviewReport:
    if bars < 2:
        raise RenderError("Le preview doit durer au moins 2 mesures")
    audio_a = decode_stereo(path_a, sample_rate)
    audio_b = decode_stereo(path_b, sample_rate)
    timing_a = analyze_timing(audio_a, sample_rate)
    timing_b = analyze_timing(audio_b, sample_rate)

    desired_rate = timing_a.bpm / timing_b.bpm
    stretch_rate = float(np.clip(desired_rate, 1.0 - max_stretch, 1.0 + max_stretch))
    transition_sec = bars * 4 * timing_a.beat_period_sec
    source_b_sec = transition_sec * stretch_rate

    start_a = max(0.0, timing_a.duration_sec - transition_sec)
    start_b = timing_b.first_beat_sec
    window_a = _slice_or_pad(audio_a, start_a, transition_sec, sample_rate)
    source_b = _slice_or_pad(audio_b, start_b, source_b_sec, sample_rate)
    window_b = _stretch_stereo(source_b, stretch_rate)
    window_b = _slice_or_pad(window_b, 0, transition_sec, sample_rate)

    candidates = _build_candidates(window_a, window_b, sample_rate, crossover_hz)
    evaluated: list[tuple[float, TransitionCandidate, np.ndarray]] = []
    for candidate in candidates:
        candidate_output, metrics = _render_candidate(
            window_a,
            window_b,
            candidate,
            sample_rate,
            timing_a.beat_period_sec,
        )
        evaluated.append(
            (
                _score_candidate(candidate_output, metrics, candidate, window_a, window_b),
                candidate,
                candidate_output,
            )
        )
    score, selected, out = max(evaluated, key=lambda item: item[0])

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
        bars=bars,
        start_a_sec=start_a,
        start_b_sec=start_b,
        candidates_evaluated=len(candidates),
        selected_profile=(
            f"score={score:.1f}; crossover={selected.crossover_hz:.0f}Hz; "
            f"swap={selected.swap_center:.2f}/{selected.swap_width:.2f}; "
            f"fade={selected.fade_shape:.2f}; midDuck={selected.mid_duck:.2f}; "
            f"echo={selected.echo_send:.2f}@{selected.echo_delay_beats:.2f}beat; "
            f"air={selected.air_pocket:.2f}; filter={selected.filter_amount:.2f} "
            f"({selected.out_highpass_hz:.0f}Hz→{selected.in_lowpass_hz:.0f}Hz); "
            f"loop={selected.loop_mix:.2f}@{selected.loop_beats:.2f}beat; "
            f"gate={selected.gate_amount:.2f}@{selected.gate_beats:.2f}beat; "
            f"lanes={selected.lane_a[0]:.2f}→{selected.lane_a[-1]:.2f}/"
            f"{selected.lane_b[0]:.2f}→{selected.lane_b[-1]:.2f}"
        ),
    )
