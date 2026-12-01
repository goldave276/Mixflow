"""Séparation en stems (drums / bass / other / vocals) d'une fenêtre de transition.

Demucs vit dans un environnement Python ISOLÉ (`backend/.venv-stems`) appelé en
sous-processus : il ne touche pas aux dépendances du backend, libère toute sa RAM à
la fin et reste optionnel (la PWA et le moteur existant fonctionnent sans lui).
On ne sépare que la fenêtre utile (~20-30 s), jamais le morceau entier, et le
résultat est mis en cache par empreinte du signal.
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import BACKEND_ROOT

STEM_NAMES = ("drums", "bass", "other", "vocals")
STEMS_PYTHON = BACKEND_ROOT / ".venv-stems" / "Scripts" / "python.exe"
STEMS_CACHE = BACKEND_ROOT / ".cache" / "stems"
DEMUCS_SAMPLE_RATE = 44100
MODEL = "htdemucs"


class StemUnavailable(RuntimeError):
    pass


def stems_available() -> bool:
    return STEMS_PYTHON.is_file()


def _fingerprint(audio: np.ndarray) -> str:
    digest = hashlib.sha1()
    digest.update(MODEL.encode())
    digest.update(str(audio.shape).encode())
    digest.update(np.ascontiguousarray(audio[:, :: max(1, audio.shape[1] // 50000)]).tobytes())
    return digest.hexdigest()[:20]


def separate_window(audio: np.ndarray, sample_rate: int = DEMUCS_SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Sépare une fenêtre stéréo `(2, N)` à 44,1 kHz. Renvoie 4 tableaux `(2, N)`."""
    if sample_rate != DEMUCS_SAMPLE_RATE:
        raise StemUnavailable(f"Demucs attend {DEMUCS_SAMPLE_RATE} Hz, reçu {sample_rate} Hz")
    if not stems_available():
        raise StemUnavailable(
            "Environnement stems absent : créer backend/.venv-stems et y installer demucs"
        )
    key = _fingerprint(audio)
    cache_dir = STEMS_CACHE / key
    if all((cache_dir / f"{name}.wav").is_file() for name in STEM_NAMES):
        return _load(cache_dir, audio.shape[1])

    with tempfile.TemporaryDirectory(prefix="mixflow_stems_") as work:
        work_dir = Path(work)
        source = work_dir / "window.wav"
        sf.write(source, audio.T, sample_rate, subtype="FLOAT")
        command = [
            str(STEMS_PYTHON), "-m", "demucs",
            "-n", MODEL, "-d", "cpu", "--float32",
            "-o", str(work_dir / "out"), str(source),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        produced = work_dir / "out" / MODEL / "window"
        if completed.returncode != 0 or not (produced / "vocals.wav").is_file():
            tail = (completed.stderr or completed.stdout)[-400:]
            raise StemUnavailable(f"Demucs a échoué ({completed.returncode}) : {tail}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        for name in STEM_NAMES:
            (cache_dir / f"{name}.wav").write_bytes((produced / f"{name}.wav").read_bytes())
    return _load(cache_dir, audio.shape[1])


def _load(cache_dir: Path, length: int) -> dict[str, np.ndarray]:
    stems: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        data, _ = sf.read(cache_dir / f"{name}.wav", dtype="float32", always_2d=True)
        stem = data.T
        if stem.shape[1] < length:
            stem = np.pad(stem, ((0, 0), (0, length - stem.shape[1])))
        stems[name] = np.ascontiguousarray(stem[:, :length])
    return stems
