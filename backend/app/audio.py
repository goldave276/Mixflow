from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np

from .schemas import AcousticSummary, SegmentFeatures


class AudioDecodeError(RuntimeError):
    pass


def decode_audio_file(path: Path, sample_rate: int) -> np.ndarray:
    """Decode any FFmpeg-supported file into mono float32 audio.

    The service deliberately does not infer a transition from BPM here. It
    receives the waveform and lets the learned audio representation describe
    timbre, texture, dynamics and musical context.
    """

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError("ffmpeg est requis pour décoder les fichiers audio")

    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(message or "FFmpeg n'a pas pu décoder le son")

    audio = np.frombuffer(completed.stdout, dtype=np.float32)
    if audio.size == 0:
        raise AudioDecodeError("Le fichier ne contient aucun échantillon audio")
    return np.ascontiguousarray(audio)


def iter_audio_windows(
    audio: np.ndarray,
    sample_rate: int,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
) -> list[tuple[float, float, np.ndarray]]:
    window_size = max(1, int(window_sec * sample_rate))
    hop_size = max(1, int(hop_sec * sample_rate))
    windows: list[tuple[float, float, np.ndarray]] = []

    start = 0
    while start < audio.size:
        end = min(audio.size, start + window_size)
        chunk = audio[start:end]
        actual_end_sec = end / sample_rate
        padded = np.zeros(window_size, dtype=np.float32)
        padded[: chunk.size] = chunk
        windows.append((start / sample_rate, actual_end_sec, padded))
        if end >= audio.size:
            break
        start += hop_size
    return windows


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-8)))


def _mean_vector(value: np.ndarray) -> list[float]:
    return [float(item) for item in np.mean(value, axis=1)]


def extract_segment_features(audio: np.ndarray, sample_rate: int) -> dict[str, object]:
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sample_rate, n_fft=2048, hop_length=512
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=sample_rate, n_fft=2048, hop_length=512
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sample_rate, n_fft=2048, hop_length=512
    )[0]
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=512)[0]
    onset = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=512)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13, hop_length=512)
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=sample_rate, n_fft=2048, hop_length=512
    )

    return {
        "rms_db": _db(float(np.mean(rms))),
        "spectral_centroid_hz": float(np.mean(centroid)),
        "spectral_bandwidth_hz": float(np.mean(bandwidth)),
        "spectral_rolloff_hz": float(np.mean(rolloff)),
        "zero_crossing_rate": float(np.mean(zcr)),
        "onset_strength": float(np.mean(onset)),
        "mfcc_mean": _mean_vector(mfcc),
        "chroma_mean": _mean_vector(chroma),
    }


def analyze_audio_file(
    path: Path,
    sample_rate: int,
    embedding_model: object | None = None,
    include_embedding: bool = True,
) -> dict[str, object]:
    audio = decode_audio_file(path, sample_rate)
    windows = iter_audio_windows(audio, sample_rate)
    segment_arrays = [window[2] for window in windows]
    embeddings: list[list[float]] = []

    if include_embedding:
        if embedding_model is None:
            raise RuntimeError("Un modèle audio est requis pour retourner un embedding")
        embeddings = embedding_model.encode(segment_arrays, sample_rate)

    segments: list[SegmentFeatures] = []
    for index, ((start_sec, end_sec, _), embedding) in enumerate(
        zip(windows, embeddings or [None] * len(windows), strict=True)
    ):
        features = extract_segment_features(segment_arrays[index], sample_rate)
        segments.append(
            SegmentFeatures(
                index=index,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                embedding=embedding,
                **features,
            )
        )

    summary_features = extract_segment_features(audio, sample_rate)
    aggregate_embedding: list[float] | None = None
    if embeddings:
        aggregate = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
        norm = float(np.linalg.norm(aggregate))
        if norm > 0:
            aggregate = aggregate / norm
        aggregate_embedding = [float(item) for item in aggregate]

    track_id = hashlib.sha256(path.read_bytes()).hexdigest()[:24]
    acoustic = AcousticSummary(
        duration_sec=round(audio.size / sample_rate, 3),
        sample_rate=sample_rate,
        rms_db=float(summary_features["rms_db"]),
        peak_db=_db(float(np.max(np.abs(audio)))),
        **{
            key: summary_features[key]
            for key in (
                "spectral_centroid_hz",
                "spectral_bandwidth_hz",
                "spectral_rolloff_hz",
                "zero_crossing_rate",
                "mfcc_mean",
                "chroma_mean",
            )
        },
    )
    dimension = len(aggregate_embedding or [])
    return {
        "track_id": track_id,
        "model_id": getattr(embedding_model, "model_id", None) if include_embedding else None,
        "embedding_dimension": dimension,
        "embedding": aggregate_embedding,
        "acoustic": acoustic,
        "segments": segments,
    }
