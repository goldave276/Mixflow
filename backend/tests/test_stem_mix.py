from __future__ import annotations

import unittest

import numpy as np

from app.stem_mix import (
    StemAction,
    baseline_vocal_overlap,
    build_stem_plan,
    describe_stem_action,
    mix_stems,
    plan_stem_transition,
)
from app.stems import STEM_NAMES
from app.transition_lab import PairWindows

SR = 8000


def _pair() -> PairWindows:
    period = 0.6
    lead, trans, tail = 8, 32, 8
    return PairWindows(
        sr=SR,
        period_a=period,
        rate=1.0,
        lead_beats=lead,
        trans_beats=trans,
        tail_beats=tail,
        a_raw=np.zeros((2, 1), dtype=np.float32),
        b_raw=np.zeros((2, 1), dtype=np.float32),
        a_start_sec=0.0,
        b_start_sec=0.0,
    )


def _stems(pair: PairWindows, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    total = pair.total_n
    a = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
    b = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
    a_end = pair.lead_n + pair.trans_n
    for name in STEM_NAMES:
        a[name][:, :a_end] = rng.standard_normal((2, a_end)).astype(np.float32) * 0.1
        b[name][:, pair.lead_n :] = rng.standard_normal((2, total - pair.lead_n)).astype(np.float32) * 0.1
    return a, b


class StemMixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pair = _pair()
        self.stems_a, self.stems_b = _stems(self.pair, 3)
        self.plan = plan_stem_transition(self.pair, self.stems_a, self.stems_b)

    def test_vocal_placement_reduces_overlap_versus_stereo_crossfade(self) -> None:
        baseline = baseline_vocal_overlap(self.pair, self.stems_a, self.stems_b)
        self.assertLess(self.plan.vocal_overlap, baseline * 0.5, (self.plan.vocal_overlap, baseline))

    def test_rhythm_section_hands_over_at_the_middle(self) -> None:
        drums_a, drums_b = self.plan.gains_a["drums"], self.plan.gains_b["drums"]
        start = self.pair.lead_n
        end = start + self.pair.trans_n
        self.assertGreater(drums_a[start + 1], 0.99)
        self.assertLess(drums_a[end - 1], 0.01)
        self.assertLess(drums_b[start + 1], 0.01)
        self.assertGreater(drums_b[end - 1], 0.99)

    def test_gains_are_bounded_and_cover_the_timeline(self) -> None:
        for gains in (self.plan.gains_a, self.plan.gains_b):
            self.assertEqual(set(gains), set(STEM_NAMES))
            for curve in gains.values():
                self.assertEqual(curve.shape, (self.pair.total_n,))
                self.assertGreaterEqual(float(curve.min()), -1e-6)
                self.assertLessEqual(float(curve.max()), 1.0 + 1e-6)

    def test_mix_is_finite_and_has_headroom(self) -> None:
        mix = mix_stems(self.stems_a, self.stems_b, self.plan)
        self.assertEqual(mix.shape, (2, self.pair.total_n))
        self.assertTrue(np.all(np.isfinite(mix)))
        self.assertLessEqual(float(np.max(np.abs(mix))), 0.98 + 1e-6)

    def test_filter_echo_and_loop_effects_render_cleanly(self) -> None:
        dry = mix_stems(self.stems_a, self.stems_b, self.plan)
        fx_action = StemAction(
            drums_swap_width=1.0,
            bass_swap_width=0.25,
            filter_sweep=0.85,
            vocal_echo=0.7,
            loop_out_beats=4.0,
        )
        fx_plan = build_stem_plan(self.pair, self.stems_a, self.stems_b, fx_action)
        fx_mix = mix_stems(self.stems_a, self.stems_b, fx_plan)
        self.assertEqual(fx_mix.shape, (2, self.pair.total_n))
        self.assertTrue(np.all(np.isfinite(fx_mix)))
        self.assertLessEqual(float(np.max(np.abs(fx_mix))), 0.98 + 1e-6)
        self.assertGreater(float(np.mean(np.abs(fx_mix - dry))), 1e-3)
        desc_hpf = describe_stem_action(fx_action)
        self.assertIn("Bass cut", desc_hpf)
        self.assertIn("Filtre HPF A", desc_hpf)
        self.assertIn("Boucle 4t", desc_hpf)

        lpf_action = StemAction(bass_swap_width=0.5, filter_sweep=-0.8, vocal_echo=0.5)
        lpf_plan = build_stem_plan(self.pair, self.stems_a, self.stems_b, lpf_action)
        lpf_mix = mix_stems(self.stems_a, self.stems_b, lpf_plan)
        self.assertEqual(lpf_mix.shape, (2, self.pair.total_n))
        self.assertTrue(np.all(np.isfinite(lpf_mix)))
        self.assertLessEqual(float(np.max(np.abs(lpf_mix))), 0.98 + 1e-6)
        self.assertGreater(float(np.mean(np.abs(lpf_mix - dry))), 1e-3)
        self.assertIn("Filtre LPF B", describe_stem_action(lpf_action))


if __name__ == "__main__":
    unittest.main()
