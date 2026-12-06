"""Séparation en stems (drums / bass / other / vocals) d'une fenêtre de transition.

Demucs vit dans un environnement Python ISOLÉ (`backend/.venv-stems`) gardé
en mémoire via un worker persistant (`scripts/demucs_worker.py`) sur GPU CUDA
(ou CPU en repli) : le modèle `htdemucs` n'est chargé qu'une seule fois, et
chaque fenêtre est mise en cache par empreinte du signal.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import BACKEND_ROOT

def _resolve_stems_python() -> Path:
    """Résout l'exécutable Python de `.venv-stems` sous Windows, macOS et Linux."""
    venv_dir = BACKEND_ROOT / ".venv-stems"
    win_py = venv_dir / "Scripts" / "python.exe"
    posix_py = venv_dir / "bin" / "python"
    if win_py.is_file():
        return win_py
    if posix_py.is_file():
        return posix_py
    return win_py if os.name == "nt" else posix_py


STEM_NAMES = ("drums", "bass", "other", "vocals")
STEMS_PYTHON = _resolve_stems_python()
WORKER_SCRIPT = BACKEND_ROOT / "scripts" / "demucs_worker.py"
STEMS_CACHE = BACKEND_ROOT / ".cache" / "stems"
DEMUCS_SAMPLE_RATE = 44100
MODEL = "htdemucs"

_WORKER_LOCK = threading.Lock()
_WORKER_PROC: subprocess.Popen[str] | None = None


class StemUnavailable(RuntimeError):
    pass


def stems_available() -> bool:
    return STEMS_PYTHON.is_file()


def _shutdown_worker() -> None:
    global _WORKER_PROC
    if _WORKER_PROC is not None:
        try:
            _WORKER_PROC.kill()
        except OSError:
            pass
        _WORKER_PROC = None


atexit.register(_shutdown_worker)


def _get_worker() -> subprocess.Popen[str]:
    global _WORKER_PROC
    if _WORKER_PROC is not None and _WORKER_PROC.poll() is None:
        return _WORKER_PROC
    _shutdown_worker()
    proc = subprocess.Popen(
        [str(STEMS_PYTHON), str(WORKER_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline().strip()
    if not ready_line:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise StemUnavailable(f"Worker Demucs arrêté au démarrage : {err[-300:]}")
    _WORKER_PROC = proc
    return proc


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
        out_dir = work_dir / "out"
        sf.write(source, audio.T, sample_rate, subtype="FLOAT")

        with _WORKER_LOCK:
            worker = _get_worker()
            assert worker.stdin is not None and worker.stdout is not None
            worker.stdin.write(json.dumps({"wav": str(source), "out": str(out_dir)}) + "\n")
            worker.stdin.flush()
            reply = worker.stdout.readline().strip()
            if not reply:
                _shutdown_worker()
                raise StemUnavailable("Worker Demucs interrompu pendant la séparation")
            payload = json.loads(reply)
            if not payload.get("ok"):
                raise StemUnavailable(f"Demucs a échoué : {payload.get('error', 'inconnu')}")

        cache_dir.mkdir(parents=True, exist_ok=True)
        for name in STEM_NAMES:
            (cache_dir / f"{name}.wav").write_bytes((out_dir / f"{name}.wav").read_bytes())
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
