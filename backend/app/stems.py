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
import shutil
import subprocess
import threading
import time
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
CALIBRATION_KEYS_PATH = BACKEND_ROOT / "data" / "models" / "calibration_stem_keys.json"
DEMUCS_SAMPLE_RATE = 44100
MODEL = "htdemucs"
DEFAULT_WORKER_IDLE_SEC = float(os.getenv("MIXFLOW_WORKER_IDLE_SEC", "300.0"))
DEFAULT_STEMS_CACHE_MAX_BYTES = 5 * 1024**3

_WORKER_LOCK = threading.Lock()
_WORKER_PROC: subprocess.Popen[str] | None = None
_IDLE_TIMER: threading.Timer | None = None


class StemUnavailable(RuntimeError):
    pass


def stems_available() -> bool:
    return STEMS_PYTHON.is_file()


def _cancel_idle_timer_locked() -> None:
    global _IDLE_TIMER
    if _IDLE_TIMER is not None:
        _IDLE_TIMER.cancel()
        _IDLE_TIMER = None


def _shutdown_worker_locked() -> bool:
    """Arrête le worker Demucs et libère son contexte CUDA en supposant `_WORKER_LOCK` acquis."""
    global _WORKER_PROC
    _cancel_idle_timer_locked()
    proc = _WORKER_PROC
    _WORKER_PROC = None
    if proc is None:
        return False
    was_running = proc.poll() is None
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.kill()
        proc.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return was_running


def _arm_idle_timer_locked(idle_sec: float | None = None) -> None:
    """Programme le déchargement automatique du worker après inactivité."""
    global _IDLE_TIMER
    _cancel_idle_timer_locked()
    delay = DEFAULT_WORKER_IDLE_SEC if idle_sec is None else float(idle_sec)
    if delay <= 0.0:
        return
    timer = threading.Timer(delay, unload_stems_worker)
    timer.daemon = True
    timer.start()
    _IDLE_TIMER = timer


def unload_stems_worker() -> bool:
    """Décharge immédiatement le worker Demucs persistant et retourne True s'il était actif."""
    with _WORKER_LOCK:
        return _shutdown_worker_locked()


atexit.register(unload_stems_worker)


def _get_worker() -> subprocess.Popen[str]:
    """Retourne le worker actif ou le démarre (sous `_WORKER_LOCK`, sans pipe stderr bloquant)."""
    global _WORKER_PROC
    if _WORKER_PROC is not None and _WORKER_PROC.poll() is None:
        return _WORKER_PROC
    _shutdown_worker_locked()
    proc = subprocess.Popen(
        [str(STEMS_PYTHON), str(WORKER_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline().strip()
    if not ready_line:
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.kill()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise StemUnavailable("Worker Demucs arrêté au démarrage")
    _WORKER_PROC = proc
    return proc


def _fingerprint(audio: np.ndarray) -> str:
    digest = hashlib.sha1()
    digest.update(MODEL.encode())
    digest.update(str(audio.shape).encode())
    digest.update(np.ascontiguousarray(audio[:, :: max(1, audio.shape[1] // 50000)]).tobytes())
    return digest.hexdigest()[:20]


def _has_cached_stems(cache_dir: Path) -> bool:
    """Vérifie la présence des 4 stems complets en FLAC (ou WAV historique)."""
    return (
        all((cache_dir / f"{name}.flac").is_file() for name in STEM_NAMES)
        or all((cache_dir / f"{name}.wav").is_file() for name in STEM_NAMES)
    )


def _load_protected_stem_keys() -> set[str]:
    """Charge les empreintes protégées contre l'éviction LRU si le manifeste existe."""
    if not CALIBRATION_KEYS_PATH.is_file():
        return set()
    try:
        raw = json.loads(CALIBRATION_KEYS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if isinstance(raw, list):
        return {str(item) for item in raw if item}
    if isinstance(raw, dict):
        keys = raw.get("keys", [])
        if isinstance(keys, list):
            return {str(item) for item in keys if item}
    return set()


def _prune_stems_cache_lru(
    max_bytes: int = DEFAULT_STEMS_CACHE_MAX_BYTES,
    cache_root: Path | None = None,
    protected_keys: set[str] | None = None,
) -> int:
    """Évince les dossiers de stems les plus anciens (LRU) jusqu'à rester <= `max_bytes`."""
    root = STEMS_CACHE if cache_root is None else cache_root
    if not root.is_dir():
        return 0
    protected = set(protected_keys) if protected_keys is not None else _load_protected_stem_keys()
    entries: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            mtime = child.stat().st_mtime
            size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        except OSError:
            continue
        total_bytes += size
        entries.append((mtime, size, child))
    if total_bytes <= max_bytes:
        return 0
    entries.sort(key=lambda item: item[0])
    removed = 0
    for _mtime, size, child in entries:
        if total_bytes <= max_bytes:
            break
        if child.name in protected:
            continue
        shutil.rmtree(child, ignore_errors=True)
        total_bytes -= size
        removed += 1
    return removed


def _cleanup_stale_tmp_dirs(cache_root: Path, max_age_sec: float = 3600.0) -> None:
    """Nettoie les répertoires temporaires `.tmp_*` abandonnés depuis plus d'une heure."""
    now = time.time()
    for child in cache_root.iterdir():
        if child.is_dir() and child.name.startswith(".tmp_"):
            try:
                if now - child.stat().st_mtime > max_age_sec:
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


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
    with _WORKER_LOCK:
        if _has_cached_stems(cache_dir):
            try:
                os.utime(cache_dir, None)
            except OSError:
                pass
            _arm_idle_timer_locked()
            return _load(cache_dir, audio.shape[1])

        STEMS_CACHE.mkdir(parents=True, exist_ok=True)
        _cleanup_stale_tmp_dirs(STEMS_CACHE)
        tmp_dir = STEMS_CACHE / f".tmp_{key}_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            source = tmp_dir / "window.wav"
            out_dir = tmp_dir / "out"
            sf.write(source, audio.T, sample_rate, subtype="FLOAT")

            worker = _get_worker()
            assert worker.stdin is not None and worker.stdout is not None
            req = {
                "wav": str(source),
                "out": str(out_dir),
                "shifts": int(os.getenv("MIXFLOW_DEMUCS_SHIFTS", "0")),
                "fp16": os.getenv("MIXFLOW_DEMUCS_FP16", "1") != "0",
            }
            worker.stdin.write(json.dumps(req) + "\n")
            worker.stdin.flush()
            reply = worker.stdout.readline().strip()
            if not reply:
                _shutdown_worker_locked()
                raise StemUnavailable("Worker Demucs interrompu pendant la séparation")
            payload = json.loads(reply)
            _arm_idle_timer_locked()
            if not payload.get("ok"):
                raise StemUnavailable(f"Demucs a échoué : {payload.get('error', 'inconnu')}")

            source.unlink(missing_ok=True)
            if not all((out_dir / f"{name}.flac").is_file() for name in STEM_NAMES):
                raise StemUnavailable("Sortie FLAC incomplète du worker Demucs")
            if not _has_cached_stems(cache_dir):
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)
                os.replace(out_dir, cache_dir)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        max_cache_bytes = int(os.getenv("MIXFLOW_STEMS_CACHE_MAX_BYTES", str(DEFAULT_STEMS_CACHE_MAX_BYTES)))
        _prune_stems_cache_lru(max_bytes=max_cache_bytes)
        return _load(cache_dir, audio.shape[1])


def _load(cache_dir: Path, length: int) -> dict[str, np.ndarray]:
    """Charge les 4 stems depuis `cache_dir` (FLAC 24-bit prioritaire, fallback WAV)."""
    stems: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        flac_path = cache_dir / f"{name}.flac"
        stem_path = flac_path if flac_path.is_file() else cache_dir / f"{name}.wav"
        data, _ = sf.read(stem_path, dtype="float32", always_2d=True)
        stem = data.T
        if stem.shape[1] < length:
            stem = np.pad(stem, ((0, 0), (0, length - stem.shape[1])))
        stems[name] = np.ascontiguousarray(stem[:, :length])
    return stems
