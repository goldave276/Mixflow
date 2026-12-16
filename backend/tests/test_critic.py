from __future__ import annotations

import unittest

import numpy as np

from app.critic import (
    CriticProfile,
    TransitionCritic,
    _coherence,
    _coherence_batch,
    calibrate_profile,
    fit_grid,
    measure,
)

SR = 22050
BPM = 100.0
BEAT = 60.0 / BPM


def _track(seconds: float, bass_hz: float, hat_offset_beats: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (basse, reste) d'un morceau synthétique : kick/beat + hats + basse tenue."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    rest = np.zeros(n, dtype=np.float64)
    kick_len = int(0.12 * SR)
    kick_t = np.arange(kick_len) / SR
    kick = np.sin(2 * np.pi * (45 + 80 * np.exp(-kick_t * 40)) * kick_t) * np.exp(-kick_t * 28)
    hat_len = int(0.03 * SR)
    hat = rng.standard_normal(hat_len) * np.exp(-np.arange(hat_len) / SR * 160)
    beat = 0
    while beat * BEAT < seconds - 0.2:
        i = int(beat * BEAT * SR)
        rest[i : i + kick_len] += kick[: n - i][:kick_len] * 0.9
        j = int((beat + 0.5 + hat_offset_beats) * BEAT * SR)
        if j + hat_len < n:
            rest[j : j + hat_len] += hat * 0.25
        beat += 1
    bass = 0.35 * np.sin(2 * np.pi * bass_hz * t) * (0.7 + 0.3 * np.sin(2 * np.pi * t / (BEAT * 4)))
    return bass.astype(np.float32), rest.astype(np.float32)


def _ramp(n: int, start: int, end: int) -> np.ndarray:
    x = np.clip((np.arange(n) - start) / max(1, end - start), 0.0, 1.0)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def _mix(seconds: float = 40.0, b_offset_beats: float = 0.0, bass_swap: bool = True, gap: bool = False) -> np.ndarray:
    n = int(seconds * SR)
    bass_a, rest_a = _track(seconds, 55.0, 0.0, 1)
    bass_b, rest_b = _track(seconds, 49.0, 0.0, 2)
    shift = int(round(b_offset_beats * BEAT * SR))
    if shift:
        bass_b = np.roll(bass_b, shift)
        rest_b = np.roll(rest_b, shift)
    start, end = int(12 * SR), int(28 * SR)
    mid = (start + end) // 2
    fade = _ramp(n, start, end)
    in_gain, out_gain = fade, 1.0 - fade
    if bass_swap:
        swap = _ramp(n, mid - int(0.2 * SR), mid + int(0.2 * SR))
        bass_in, bass_out = swap, 1.0 - swap
    else:
        bass_in = np.where(np.arange(n) >= start, 1.0, 0.0).astype(np.float32)
        bass_out = np.where(np.arange(n) <= end, 1.0, 0.0).astype(np.float32)
    mix = bass_a * bass_out + rest_a * out_gain + bass_b * bass_in + rest_b * in_gain
    if gap:
        mix[int(18 * SR) : int(20 * SR)] = 0.0
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.8
    return np.stack([mix, mix]).astype(np.float32)


class CriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.critic = TransitionCritic()
        cls.good = cls.critic.score(_mix(), SR)

    def test_clean_transition_scores_high(self) -> None:
        self.assertGreater(self.good.overall, 0.7, self.good.to_json())

    def test_beat_offset_is_penalised(self) -> None:
        for offset in (0.5, 0.25):
            bad = self.critic.score(_mix(b_offset_beats=offset), SR)
            self.assertLess(bad.scores["rhythm"], self.good.scores["rhythm"] - 0.2, (offset, bad.to_json()))
            self.assertLess(bad.overall, self.good.overall)

    def test_bass_collision_is_penalised(self) -> None:
        bad = self.critic.score(_mix(bass_swap=False), SR)
        self.assertLess(bad.scores["bass"], self.good.scores["bass"] - 0.2, bad.to_json())
        self.assertLess(bad.overall, self.good.overall)

    def test_silence_gap_is_penalised(self) -> None:
        bad = self.critic.score(_mix(gap=True), SR)
        self.assertLess(bad.scores["loudness"], self.good.scores["loudness"] - 0.3, bad.to_json())
        self.assertLess(bad.overall, self.good.overall)

    def test_clipping_is_penalised(self) -> None:
        loud = np.clip(_mix() * 3.0, -1.0, 1.0)
        bad = self.critic.score(loud, SR)
        self.assertLess(bad.scores["headroom"], 0.5, bad.to_json())

    def test_calibration_widens_tolerance_from_references(self) -> None:
        raw = measure(_mix(), SR)
        stressed = dict(raw)
        stressed["bass_spike_db"] = 5.0
        profile = calibrate_profile([stressed, stressed, stressed])
        self.assertEqual(profile.source, "calibrated")
        self.assertGreater(profile.limits["bass_spike_db"][0], 5.0)
        restored = CriticProfile.from_json(profile.to_json())
        self.assertEqual(restored.limits, profile.limits)

    def test_polyrhythmic_grid_and_long_mid_drift_are_evaluated(self) -> None:
        # Morceau 114 BPM avec accentuation 2:3 sur les hautes fréquences (piège afro fréquent).
        seconds = 32.0
        n = int(seconds * SR)
        t = np.arange(n) / SR
        beat_sec = 60.0 / 114.0
        kick_len = int(0.09 * SR)
        kt = np.arange(kick_len) / SR
        kick = np.sin(2 * np.pi * 58.0 * kt) * np.exp(-kt * 26.0) * 0.65
        sig = 0.2 * np.sin(2 * np.pi * 55.0 * t)
        for b in range(int(seconds / beat_sec)):
            i = int(b * beat_sec * SR)
            if i + kick_len < n:
                sig[i : i + kick_len] += kick
        # Impulsions hautes fréquences en 2:3 (76 BPM) pour tester l'ancrage kick.
        poly_sec = 60.0 / 76.0
        for p in range(int(seconds / poly_sec)):
            j = int(p * poly_sec * SR)
            if j + int(0.02 * SR) < n:
                sig[j : j + int(0.02 * SR)] += 0.15 * np.sin(2 * np.pi * 2400.0 * np.arange(int(0.02 * SR)) / SR)
        clean_rep = self.critic.score(np.stack([sig, sig]).astype(np.float32), SR)
        self.assertEqual(clean_rep.raw["grid_evaluated"], 1.0, clean_rep.to_json())
        self.assertLess(clean_rep.raw["grid_shift"], 0.12, clean_rep.to_json())

        # Dérive uniquement dans le tiers central d'une transition longue (>= 24 s).
        drifted = sig.copy()
        mid_s, mid_e = n // 3, (2 * n) // 3
        drifted[mid_s:mid_e] = np.roll(drifted[mid_s:mid_e], int(0.35 * beat_sec * SR))
        drift_rep = self.critic.score(np.stack([drifted, drifted]).astype(np.float32), SR)
        self.assertEqual(drift_rep.raw["grid_evaluated"], 1.0, drift_rep.to_json())
        self.assertGreater(drift_rep.raw["grid_shift"], clean_rep.raw["grid_shift"] + 0.15, drift_rep.to_json())

    def test_unreadable_grid_caps_rhythm_score_below_fallback_and_guard(self) -> None:
        raw = {
            "pulse_spread": 0.0,
            "grid_shift": 0.0,
            "tempo_gap_pct": 0.0,
            "grid_evaluated": 0.0,
            "bass_spike_db": 0.0,
            "loudness_dev_db": 0.0,
            "clip_fraction": 0.0,
            "phase_issue": 0.0,
        }
        unreadable = self.critic.score_raw(raw)
        self.assertLessEqual(unreadable.scores["rhythm"], 0.42, unreadable.to_json())
        self.assertLess(unreadable.scores["rhythm"], 0.45, unreadable.to_json())

        evaluated = self.critic.score_raw({**raw, "grid_evaluated": 1.0})
        self.assertEqual(evaluated.scores["rhythm"], 1.0, evaluated.to_json())

    def test_coherence_batch_and_fit_grid_match_scalar_reference(self) -> None:
        rng = np.random.default_rng(19)
        onset = (rng.random(420) ** 2).astype(np.float64)
        base_period = 24.5
        offset = 37
        periods = base_period * (1.0 + np.linspace(-0.06, 0.06, 241))

        batch = _coherence_batch(onset, periods, offset=offset)
        scalar = np.asarray([_coherence(onset, float(p), offset=offset) for p in periods], dtype=np.complex128)
        np.testing.assert_allclose(batch, scalar, atol=1e-12, rtol=1e-12)

        best_period, n0, conf, noise = fit_grid(onset, offset, base_period)
        ref_period, ref_val = base_period, 0j
        for cand in periods:
            val = _coherence(onset, float(cand), offset)
            if abs(val) > abs(ref_val):
                ref_period, ref_val = float(cand), val
        ref_n0 = (-float(np.angle(ref_val)) * ref_period / (2.0 * np.pi)) % ref_period
        ref_noise = max(abs(_coherence(onset, float(p), offset)) for p in ref_period * np.linspace(1.37, 1.45, 81))
        self.assertAlmostEqual(best_period, ref_period, places=12)
        self.assertAlmostEqual(n0, ref_n0, places=12)
        self.assertAlmostEqual(conf, abs(ref_val), places=12)
        self.assertAlmostEqual(noise, ref_noise, places=12)

        self.assertEqual(fit_grid(np.zeros(64, dtype=np.float64), offset, base_period), (base_period, 0.0, 0.0, 0.0))

    def test_measure_resamples_8k_via_resample_poly(self) -> None:
        sr_8k = 8000
        seconds = 32.0
        n = int(seconds * sr_8k)
        t = np.arange(n, dtype=np.float64) / sr_8k
        kick_len = int(0.10 * sr_8k)
        kt = np.arange(kick_len, dtype=np.float64) / sr_8k
        kick = np.sin(2.0 * np.pi * (45.0 + 70.0 * np.exp(-kt * 35.0)) * kt) * np.exp(-kt * 25.0)
        sig = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
        for beat in range(int(seconds / BEAT)):
            start = int(beat * BEAT * sr_8k)
            if start + kick_len < n:
                sig[start : start + kick_len] += 0.7 * kick
        audio = np.stack([sig, sig]).astype(np.float32)

        raw = measure(audio, sr_8k)
        self.assertTrue(all(np.isfinite(val) for val in raw.values()), raw)
        self.assertEqual(raw["grid_evaluated"], 1.0, raw)
        report = self.critic.score_raw(raw)
        self.assertGreater(report.overall, 0.7, report.to_json())


if __name__ == "__main__":
    unittest.main()
