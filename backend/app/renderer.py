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


def _smoothstep(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def render_preview(
    path_a: Path,
    path_b: Path,
    output_path: Path,
    bars: int = 8,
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

    low_a, high_a = _split_low(window_a, sample_rate, crossover_hz)
    low_b, high_b = _split_low(window_b, sample_rate, crossover_hz)
    progress = np.linspace(0.0, 1.0, window_a.shape[1], endpoint=False, dtype=np.float32)
    fade_a = np.cos(progress * np.pi / 2.0)
    fade_b = np.sin(progress * np.pi / 2.0)
    bass_swap = _smoothstep((progress - 0.42) / 0.16)
    out = (
        high_a * fade_a
        + high_b * fade_b
        + low_a * (1.0 - bass_swap) * fade_a
        + low_b * bass_swap * fade_b
    ).astype(np.float32)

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
    )
