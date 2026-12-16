from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import main as main_app
from app import stems as stems_mod
from app.stems import (
    DEMUCS_SAMPLE_RATE,
    STEM_NAMES,
    _fingerprint,
    _has_cached_stems,
    _load,
    _prune_stems_cache_lru,
    separate_window,
    stems_available,
    unload_stems_worker,
)


class StemsTests(unittest.TestCase):
    def tearDown(self) -> None:
        unload_stems_worker()

    def test_prune_stems_cache_lru_evicts_oldest_and_keeps_protected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "old_key"
            protected_dir = root / "protected_key"
            recent_dir = root / "recent_key"
            tmp_dir = root / ".tmp_inflight"
            for folder in (old_dir, protected_dir, recent_dir, tmp_dir):
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "drums.flac").write_bytes(b"x" * 2048)

            os.utime(protected_dir, (50.0, 50.0))
            os.utime(old_dir, (100.0, 100.0))
            os.utime(recent_dir, (300.0, 300.0))
            os.utime(tmp_dir, (10.0, 10.0))

            keys_manifest = root / "calibration_stem_keys.json"
            keys_manifest.write_text(json.dumps(["protected_key"]), encoding="utf-8")

            with patch.object(stems_mod, "CALIBRATION_KEYS_PATH", keys_manifest):
                removed = _prune_stems_cache_lru(max_bytes=4500, cache_root=root)

            self.assertEqual(removed, 1)
            self.assertFalse(old_dir.exists())
            self.assertTrue(protected_dir.exists())
            self.assertTrue(recent_dir.exists())
            self.assertTrue(tmp_dir.exists())

    def test_load_reads_flac_24bit_and_wav_fallback_with_padding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flac_dir = root / "flac_entry"
            wav_dir = root / "wav_entry"
            flac_dir.mkdir()
            wav_dir.mkdir()

            t = np.arange(4410, dtype=np.float32) / DEMUCS_SAMPLE_RATE
            sig = np.stack([0.4 * np.sin(2 * np.pi * 220.0 * t), -0.4 * np.sin(2 * np.pi * 220.0 * t)])
            for name in STEM_NAMES:
                sf.write(flac_dir / f"{name}.flac", sig.T, DEMUCS_SAMPLE_RATE, format="FLAC", subtype="PCM_24")
                sf.write(wav_dir / f"{name}.wav", sig.T, DEMUCS_SAMPLE_RATE, subtype="FLOAT")

            self.assertTrue(_has_cached_stems(flac_dir))
            self.assertTrue(_has_cached_stems(wav_dir))

            loaded_flac = _load(flac_dir, 6000)
            for name in STEM_NAMES:
                arr = loaded_flac[name]
                self.assertEqual(arr.shape, (2, 6000))
                self.assertEqual(arr.dtype, np.float32)
                self.assertTrue(arr.flags["C_CONTIGUOUS"])
                np.testing.assert_allclose(arr[:, :4410], sig, atol=1e-4)
                np.testing.assert_allclose(arr[:, 4410:], 0.0, atol=1e-7)

            loaded_wav = _load(wav_dir, 2000)
            for name in STEM_NAMES:
                self.assertEqual(loaded_wav[name].shape, (2, 2000))
                np.testing.assert_allclose(loaded_wav[name], sig[:, :2000], atol=1e-6)

    def test_separate_window_cache_hit_touches_mtime_without_starting_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp)
            audio = np.zeros((2, 4410), dtype=np.float32)
            audio[0, :100] = 0.25
            key = _fingerprint(audio)
            cache_dir = cache_root / key
            cache_dir.mkdir(parents=True, exist_ok=True)
            for idx, name in enumerate(STEM_NAMES):
                val = np.full((4410, 2), 0.1 * (idx + 1), dtype=np.float32)
                sf.write(cache_dir / f"{name}.flac", val, DEMUCS_SAMPLE_RATE, format="FLAC", subtype="PCM_24")
            os.utime(cache_dir, (1000.0, 1000.0))

            with (
                patch.object(stems_mod, "STEMS_CACHE", cache_root),
                patch.object(stems_mod, "stems_available", return_value=True),
                patch.object(stems_mod, "_get_worker", side_effect=AssertionError("worker ne doit pas démarrer")),
            ):
                stems = separate_window(audio, DEMUCS_SAMPLE_RATE)

            self.assertGreater(cache_dir.stat().st_mtime, 1000.0)
            self.assertEqual(set(stems), set(STEM_NAMES))
            self.assertAlmostEqual(float(np.mean(stems["drums"])), 0.1, places=4)

    def test_unload_gpu_endpoint_returns_200_when_idle(self) -> None:
        unload_stems_worker()
        client = TestClient(main_app.app)
        resp = client.post("/v1/system/unload-gpu")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok", "unloaded": False})

    @unittest.skipUnless(
        os.getenv("MIXFLOW_SLOW") == "1" and stems_available(),
        "Environnement Demucs/GPU requis (MIXFLOW_SLOW=1)",
    )
    def test_real_demucs_fp16_flac_and_unload_gpu_roundtrip(self) -> None:
        n = 2 * DEMUCS_SAMPLE_RATE
        t = np.arange(n, dtype=np.float32) / DEMUCS_SAMPLE_RATE
        mono = 0.35 * np.sin(2.0 * np.pi * 110.0 * t) + 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
        audio = np.stack([mono, mono]).astype(np.float32)
        key = _fingerprint(audio)

        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp)
            try:
                with patch.object(stems_mod, "STEMS_CACHE", cache_root):
                    stems_first = separate_window(audio, DEMUCS_SAMPLE_RATE)
                    cache_dir = cache_root / key
                    self.assertTrue(cache_dir.is_dir())
                    for name in STEM_NAMES:
                        flac_file = cache_dir / f"{name}.flac"
                        self.assertTrue(flac_file.is_file(), flac_file)
                        info = sf.info(flac_file)
                        self.assertEqual(info.format, "FLAC")
                        self.assertEqual(info.subtype, "PCM_24")
                        self.assertEqual(stems_first[name].shape, (2, n))
                        self.assertTrue(np.all(np.isfinite(stems_first[name])))
                    self.assertEqual(list(cache_root.glob(".tmp_*")), [])

                    with patch.object(
                        stems_mod,
                        "_get_worker",
                        side_effect=AssertionError("le cache hit ne doit pas appeler le worker"),
                    ):
                        stems_cached = separate_window(audio, DEMUCS_SAMPLE_RATE)
                    for name in STEM_NAMES:
                        np.testing.assert_allclose(stems_first[name], stems_cached[name], atol=1e-6)

                client = TestClient(main_app.app)
                unload_first = client.post("/v1/system/unload-gpu")
                self.assertEqual(unload_first.status_code, 200)
                self.assertEqual(unload_first.json(), {"status": "ok", "unloaded": True})

                unload_second = client.post("/v1/system/unload-gpu")
                self.assertEqual(unload_second.status_code, 200)
                self.assertEqual(unload_second.json(), {"status": "ok", "unloaded": False})
            finally:
                unload_stems_worker()


if __name__ == "__main__":
    unittest.main()
