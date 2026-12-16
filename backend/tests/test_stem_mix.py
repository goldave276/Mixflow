from __future__ import annotations

import unittest

import numpy as np

from app.harmony import harmonic_compatibility
from app.stem_mix import (
    CROSSOVER_HZ,
    ENVELOPE_HOP_SEC,
    SOBER_ARCHETYPES,
    CreativeTool,
    StemAction,
    _frame_envelope,
    _lr4_split,
    _vocal_boundary_cost_from_env,
    _vocal_overlap_from_env,
    calibrate_stem_levels,
    baseline_vocal_overlap,
    build_stem_plan,
    mix_stems,
    passes_archetype_invariants,
    plan_stem_transition,
    vocal_boundary_cost,
    vocal_overlap,
)
from app.stems import STEM_NAMES
from app.transition_lab import (
    BEAT_TRACK_SR,
    PairWindows,
    _find_groove_bar_entry,
    _resolve_adaptive_bars,
    finalize,
    select_structural_exit_a,
)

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
    @classmethod
    def setUpClass(cls) -> None:
        cls.pair = _pair()
        cls.stems_a, cls.stems_b = _stems(cls.pair, 3)
        cls.plan = plan_stem_transition(cls.pair, cls.stems_a, cls.stems_b)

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

    def test_short_tempo_matched_transition_uses_sequential_drum_relay(self) -> None:
        action = StemAction(drums_swap_pos=0.53, drums_swap_width=1.8, bass_swap_pos=0.53)
        plan = build_stem_plan(self.pair, self.stems_a, self.stems_b, action)
        sl = slice(self.pair.lead_n, self.pair.lead_n + self.pair.trans_n)
        overlap = float(np.mean(plan.gains_a["drums"][sl] * plan.gains_b["drums"][sl]))
        self.assertLess(overlap, 0.01)

    def test_creative_mode_does_not_override_the_mix_geometry(self) -> None:
        action = StemAction(
            drums_swap_pos=0.36,
            bass_swap_pos=0.60,
            other_overlap=0.82,
            a_vocal_out_pos=0.70,
            b_vocal_in_pos=0.46,
        )
        relay = build_stem_plan(
            self.pair,
            self.stems_a,
            self.stems_b,
            action,
            transition_mode="relay_cut",
        )
        creative = build_stem_plan(
            self.pair,
            self.stems_a,
            self.stems_b,
            action,
            transition_mode="echo_freeze",
        )
        for stem in STEM_NAMES:
            np.testing.assert_allclose(relay.gains_a[stem], creative.gains_a[stem])
            np.testing.assert_allclose(relay.gains_b[stem], creative.gains_b[stem])
        self.assertEqual(relay.a_vocal_out_beat, creative.a_vocal_out_beat)
        self.assertEqual(relay.b_vocal_in_beat, creative.b_vocal_in_beat)
        self.assertEqual(relay.a_echo_throw, creative.a_echo_throw)

    def test_audio_guided_handoff_moves_a_stale_drum_action(self) -> None:
        stems_a = {name: np.zeros_like(self.stems_a[name]) for name in STEM_NAMES}
        stems_b = {name: np.zeros_like(self.stems_b[name]) for name in STEM_NAMES}
        start = self.pair.lead_n
        handoff = start + self.pair.beat(24)
        end = start + self.pair.trans_n
        stems_a["drums"][:, start:handoff] = 0.25
        stems_b["drums"][:, handoff:end] = 0.25
        plan = build_stem_plan(
            self.pair,
            stems_a,
            stems_b,
            StemAction(drums_swap_pos=0.35),
            transition_mode="relay_cut",
        )
        early = start + self.pair.beat(12)
        late = start + self.pair.beat(24)
        self.assertLess(float(plan.gains_b["drums"][early]), 0.15)
        self.assertGreater(float(plan.gains_b["drums"][late]), 0.35)
        self.assertGreater(float(plan.gains_b["drums"][late + self.pair.beat(4)]), 0.90)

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

    def test_groove_entry_waits_for_first_energetic_bar(self) -> None:
        period = 0.5
        bar_sec = 4.0 * period  # 2.0s par mesure
        n = int(32.0 * BEAT_TRACK_SR)
        mono = np.zeros(n, dtype=np.float32)
        # Mesures 0..4 (0..10s) faibles, drop fort à partir de la mesure 5 (10s).
        rng = np.random.default_rng(42)
        drop_idx = int(10.0 * BEAT_TRACK_SR)
        mono[:drop_idx] = rng.standard_normal(drop_idx).astype(np.float32) * 0.05
        mono[drop_idx:] = rng.standard_normal(n - drop_idx).astype(np.float32) * 0.40
        entry = _find_groove_bar_entry(mono, 0.0, period)
        self.assertGreaterEqual(entry, 5.0 * bar_sec - 1e-3)

    def test_vocal_boundary_cost_prefers_natural_vocal_pause(self) -> None:
        total = self.pair.total_n
        voc_a = np.zeros((2, total), dtype=np.float32)
        voc_b = np.zeros((2, total), dtype=np.float32)
        # A chante sur les 16 premiers temps puis se tait ; B commence à chanter à partir du temps 16.
        rng = np.random.default_rng(7)
        s_mid = self.pair.lead_n + self.pair.beat(16)
        s_end = self.pair.lead_n + self.pair.trans_n
        voc_a[:, self.pair.lead_n : s_mid] = rng.standard_normal((2, s_mid - self.pair.lead_n)).astype(np.float32) * 0.2
        voc_b[:, s_mid:s_end] = rng.standard_normal((2, s_end - s_mid)).astype(np.float32) * 0.2

        clean_cost = vocal_boundary_cost(self.pair, voc_a, voc_b, 16.0, 16.0, 4.0)
        chopped_cost = vocal_boundary_cost(self.pair, voc_a, voc_b, 10.0, 24.0, 4.0)
        self.assertLess(clean_cost, chopped_cost - 0.2)

    def test_tension_cut_clears_a_rhythm_before_drop_beat(self) -> None:
        action = StemAction(drums_swap_pos=0.50, bass_swap_pos=0.50, other_overlap=0.80)
        plan = build_stem_plan(
            self.pair,
            self.stems_a,
            self.stems_b,
            action,
            tension_cut_beats=1.5,
            harmony_score=0.35,
        )
        # Juste avant le temps 16 (drop_beat = 16.0), A coupe sa batterie/basse et B reste à 0.
        cut_mid = self.pair.lead_n + self.pair.beat(15.2)
        after_drop = self.pair.lead_n + self.pair.beat(16.5)
        self.assertLess(float(plan.gains_a["drums"][cut_mid]), 0.05)
        self.assertLess(float(plan.gains_b["drums"][cut_mid]), 0.05)
        self.assertGreater(float(plan.gains_b["drums"][after_drop]), 0.95)
        # Conflit harmonique -> superposition simultanée des mélodies (`other_a * other_b`) fortement réduite.
        plain = build_stem_plan(self.pair, self.stems_a, self.stems_b, action)
        sl = slice(self.pair.lead_n, self.pair.lead_n + self.pair.trans_n)
        clash_prod = float(np.mean(plan.gains_a["other"][sl] * plan.gains_b["other"][sl]))
        plain_prod = float(np.mean(plain.gains_a["other"][sl] * plain.gains_b["other"][sl]))
        self.assertLess(clash_prod, plain_prod * 0.5)

    def test_harmonic_compatibility_distinguishes_match_and_clash(self) -> None:
        sr = 22050
        t = np.arange(sr * 3, dtype=np.float32) / sr
        chord_am = (np.sin(2 * np.pi * 220.0 * t) + np.sin(2 * np.pi * 261.63 * t) + np.sin(2 * np.pi * 329.63 * t)).astype(np.float32)
        chord_bbm = (np.sin(2 * np.pi * 233.08 * t) + np.sin(2 * np.pi * 277.18 * t) + np.sin(2 * np.pi * 349.23 * t)).astype(np.float32)
        score_same, code_a, code_b = harmonic_compatibility(chord_am, chord_am, sr)
        score_clash, _, _ = harmonic_compatibility(chord_am, chord_bbm, sr)
        self.assertEqual(code_a, code_b)
        self.assertGreater(score_same, 0.95)
        self.assertGreater(score_same, score_clash + 0.25)

    def test_long_20_bar_transition_preserves_breathing_room_and_adaptive_bars(self) -> None:
        self.assertEqual(_resolve_adaptive_bars(24, 210.0, 210.0, 0.52, 0.52, 8, 8), 24)
        self.assertEqual(_resolve_adaptive_bars(24, 42.0, 42.0, 0.52, 0.52, 8, 8), 12)

        long_pair = PairWindows(
            sr=SR,
            period_a=0.55,
            rate=1.0,
            lead_beats=8,
            trans_beats=80,
            tail_beats=8,
            a_raw=np.zeros((2, 1), dtype=np.float32),
            b_raw=np.zeros((2, 1), dtype=np.float32),
            a_start_sec=0.0,
            b_start_sec=0.0,
        )
        stems_a, stems_b = _stems(long_pair, 11)
        # Voix A uniquement sur les 20 premiers temps ; voix B à partir du temps 52.
        s_a_stop = long_pair.lead_n + long_pair.beat(20)
        s_b_start = long_pair.lead_n + long_pair.beat(52)
        stems_a["vocals"][:, s_a_stop:] = 0.0
        stems_b["vocals"][:, :s_b_start] = 0.0

        plan = plan_stem_transition(long_pair, stems_a, stems_b)
        self.assertLess(plan.vocal_overlap, 0.01)
        self.assertGreaterEqual(plan.a_vocal_out_beat, 8.0)
        self.assertLessEqual(plan.b_vocal_in_beat, 72.0)
        self.assertLess(
            vocal_boundary_cost(long_pair, stems_a["vocals"], stems_b["vocals"], 20.0, 52.0, 6.0),
            0.15,
        )

    def test_incompatible_tempo_pair_uses_non_overlapping_handover(self) -> None:
        mismatch_pair = PairWindows(
            sr=SR,
            period_a=0.47,  # ~128 BPM
            rate=1.0,
            lead_beats=8,
            trans_beats=16,
            tail_beats=8,
            a_raw=np.zeros((2, 1), dtype=np.float32),
            b_raw=np.zeros((2, 1), dtype=np.float32),
            a_start_sec=0.0,
            b_start_sec=0.0,
            tempo_matched=False,
        )
        stems_a, stems_b = _stems(mismatch_pair, 19)
        plan = build_stem_plan(mismatch_pair, stems_a, stems_b, StemAction())
        sl = slice(mismatch_pair.lead_n, mismatch_pair.lead_n + mismatch_pair.trans_n)
        # Les drums et basses de A et B ne doivent jamais jouer ensemble quand les tempos sont incompatibles.
        drums_overlap = float(np.mean(plan.gains_a["drums"][sl] * plan.gains_b["drums"][sl]))
        bass_overlap = float(np.mean(plan.gains_a["bass"][sl] * plan.gains_b["bass"][sl]))
        self.assertLess(drums_overlap, 0.01)
        self.assertLess(bass_overlap, 0.01)

    def test_creative_fx_primitives_preserve_headroom_and_modify_mix(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 23)
        clean_plan = build_stem_plan(pair, stems_a, stems_b, StemAction())
        fx_action = StemAction(
            a_hpf_sweep=0.8,
            a_echo_throw=0.7,
            b_lpf_intro=0.75,
            loop_a_beats=2.0,
        ).clamped()
        self.assertEqual(fx_action.loop_a_beats, 2.0)
        fx_plan = build_stem_plan(pair, stems_a, stems_b, fx_action)
        clean_mix = mix_stems(stems_a, stems_b, clean_plan)
        fx_mix = mix_stems(stems_a, stems_b, fx_plan)
        self.assertTrue(np.all(np.isfinite(fx_mix)))
        self.assertLessEqual(float(np.max(np.abs(fx_mix))), 0.99)
        self.assertGreater(float(np.mean(np.abs(fx_mix - clean_mix))), 1e-4)

    def test_creative_tool_chain_is_bounded_and_empty_chain_is_backward_compatible(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 29)
        plan = build_stem_plan(pair, stems_a, stems_b, StemAction())
        clean = mix_stems(stems_a, stems_b, plan)
        tools = (
            CreativeTool("stutter", "a_drums", 8.0, 2.0, 0.75),
            CreativeTool("silence_cut", "b_other", 18.0, 1.0, 0.65),
            CreativeTool("reverse_throw", "a_vocals", 24.0, 2.0, 0.8),
        )
        creative = mix_stems(stems_a, stems_b, plan, tool_chain=tools)
        self.assertTrue(np.all(np.isfinite(creative)))
        self.assertLessEqual(float(np.max(np.abs(creative))), 0.99)
        self.assertGreater(float(np.mean(np.abs(creative - clean))), 1e-5)
        self.assertTrue(np.allclose(clean, mix_stems(stems_a, stems_b, plan, tool_chain=())))
        self.assertEqual(CreativeTool.from_json(tools[0].to_json(), pair.trans_beats), tools[0].clamped(pair.trans_beats))

    def test_stem_level_calibration_reduces_drum_and_other_mismatch(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 37)
        stems_b["drums"] *= 3.0
        stems_b["other"] *= 0.25
        calibrated_a, calibrated_b = calibrate_stem_levels(stems_a, stems_b, pair)
        start, end = pair.lead_n, pair.lead_n + pair.trans_n
        for name in ("drums", "other"):
            rms_a = float(np.sqrt(np.mean(calibrated_a[name][:, start:end] ** 2)))
            rms_b = float(np.sqrt(np.mean(calibrated_b[name][:, start:end] ** 2)))
            self.assertLess(abs(rms_a - rms_b), max(0.02, 0.35 * max(rms_a, rms_b)))

    def test_low_other_overlap_does_not_start_b_at_transition_zero(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 43)
        plan = build_stem_plan(
            pair,
            stems_a,
            stems_b,
            StemAction(other_overlap=0.30),
            harmony_score=0.9,
        )
        early_b = plan.gains_b["other"][pair.lead_n : pair.lead_n + pair.beat(8)]
        self.assertLess(float(np.max(early_b)), 1e-5)
        handoff_b = plan.gains_b["other"][pair.lead_n + pair.beat(14) : pair.lead_n + pair.beat(24)]
        self.assertGreater(float(np.max(handoff_b)), 0.2)

    def test_structural_exit_radar_avoids_cutting_before_upcoming_climax(self) -> None:
        # Fenêtre 1 (pos 60) : énergie moyenne juste avant un gros climax (pos 70..80).
        # Fenêtre 2 (pos 90) : sortie après climax, avant une outro morte (pos 100).
        candidates = [
            (60.0, 0.55, 0.55, 0.50),
            (70.0, 1.00, 0.95, 0.85),
            (80.0, 0.92, 0.88, 0.78),
            (90.0, 0.82, 0.75, 0.68),
            (100.0, 0.25, 0.20, 0.15),
        ]
        chosen = select_structural_exit_a(candidates, peak_a=1.0)
        self.assertIn(chosen, (70.0, 80.0, 90.0))
        self.assertNotEqual(chosen, 60.0)
        self.assertNotEqual(chosen, 100.0)

    def test_finalize_soft_limiter_prevents_clipping_while_preserving_dynamics(self) -> None:
        hot = np.array([[0.5, 1.3, -1.6], [0.4, -0.92, 1.1]], dtype=np.float32)
        limited = finalize(hot, ceiling=0.98)
        self.assertLessEqual(float(np.max(np.abs(limited))), 0.98)
        self.assertAlmostEqual(float(limited[0, 0]), 0.5, places=5)

    def test_hard_zero_double_vocals_prevents_overlap_even_when_actions_overlap(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 31)
        overlapping_action = StemAction(
            a_vocal_out_pos=0.95,
            b_vocal_in_pos=0.10,
            vocal_ramp_beats=6.0,
        )
        plan = build_stem_plan(pair, stems_a, stems_b, overlapping_action)
        self.assertLessEqual(plan.a_vocal_out_beat - plan.b_vocal_in_beat, 8.0)
        self.assertLess(plan.vocal_overlap, 0.12)

    def test_vocal_env_helpers_match_public_wrappers_bit_for_bit(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 51)
        hop = max(1, int(ENVELOPE_HOP_SEC * pair.sr))
        env_a = _frame_envelope(stems_a["vocals"], hop)
        env_b = _frame_envelope(stems_b["vocals"], hop)
        gain_a = np.linspace(1.0, 0.0, pair.total_n, dtype=np.float32)
        gain_b = np.linspace(0.0, 1.0, pair.total_n, dtype=np.float32)
        self.assertAlmostEqual(
            _vocal_overlap_from_env(pair, env_a, env_b, gain_a, gain_b, hop),
            vocal_overlap(pair, stems_a["vocals"], stems_b["vocals"], gain_a, gain_b),
            places=15,
        )
        self.assertAlmostEqual(
            _vocal_boundary_cost_from_env(pair, env_a, env_b, 16.0, 18.0, 4.0, hop),
            vocal_boundary_cost(pair, stems_a["vocals"], stems_b["vocals"], 16.0, 18.0, 4.0),
            places=15,
        )

    def test_lr4_split_separates_140hz_and_bass_swap_cuts_a_other(self) -> None:
        n = SR * 4
        t = np.arange(n, dtype=np.float32) / SR
        low_tone = 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
        high_tone = 0.5 * np.sin(2.0 * np.pi * 1200.0 * t)
        sig = np.stack([low_tone + high_tone, low_tone + high_tone]).astype(np.float32)
        low, high = _lr4_split(sig, SR, CROSSOVER_HZ)
        self.assertGreater(float(np.sqrt(np.mean(low**2))), 0.30)
        self.assertGreater(float(np.sqrt(np.mean(high**2))), 0.30)
        corr_low = float(np.mean(low[0] * low_tone))
        corr_high_leak = abs(float(np.mean(low[0] * high_tone)))
        self.assertGreater(corr_low, 10.0 * max(corr_high_leak, 1e-6))
        np.testing.assert_allclose(low + high, sig, atol=1e-5)

        pair = _pair()
        stems_a, stems_b = _stems(pair, 61)
        # Remplir other de A avec un sub à 60 Hz pour vérifier aussi le filtre < 140 Hz sur other.
        t_pair = np.arange(pair.total_n, dtype=np.float32) / SR
        stems_a["other"] = np.stack([0.4 * np.sin(2.0 * np.pi * 60.0 * t_pair)] * 2).astype(np.float32)
        stems_b["other"] = np.stack([0.4 * np.sin(2.0 * np.pi * 60.0 * t_pair)] * 2).astype(np.float32)
        plan = build_stem_plan(
            pair,
            stems_a,
            stems_b,
            StemAction(other_overlap=0.35),
            harmony_score=0.90,
            transition_mode="bass_swap",
        )
        self.assertEqual(plan.archetype, "bass_swap")
        trans_slice = plan.gains_a["other"][pair.lead_n : pair.lead_n + pair.trans_n]
        self.assertLess(float(np.max(np.abs(trans_slice))), 1e-6)
        mixed = mix_stems(stems_a, stems_b, plan)
        self.assertEqual(mixed.shape, (2, pair.total_n))

    def test_five_archetype_invariants_reject_illegal_combinations(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 67)
        # Forcer des voix propres pour isoler les invariants par archétype.
        stems_a["vocals"][:, pair.lead_n + pair.beat(4) :] = 0.0
        stems_b["vocals"][:, : pair.lead_n + pair.beat(20)] = 0.0

        clean_act = StemAction(
            drums_swap_width=2.0,
            bass_swap_width=2.0,
            other_overlap=0.35,
            a_vocal_out_pos=0.25,
            b_vocal_in_pos=0.65,
            a_hpf_sweep=0.60,
            a_echo_throw=0.60,
            b_lpf_intro=0.60,
            loop_a_beats=0.0,
        )
        plan_bass = build_stem_plan(pair, stems_a, stems_b, clean_act, harmony_score=0.85, transition_mode="bass_swap")
        self.assertTrue(passes_archetype_invariants(pair, clean_act, plan_bass, "bass_swap", harmony_score=0.85))
        self.assertFalse(passes_archetype_invariants(pair, clean_act, plan_bass, "bass_swap", harmony_score=0.40))
        self.assertFalse(passes_archetype_invariants(pair, clean_act, plan_bass, "bass_swap", tension_cut_beats=1.0))

        wide_drums = StemAction(**{**clean_act.__dict__, "drums_swap_width": 6.0})
        plan_drum = build_stem_plan(pair, stems_a, stems_b, wide_drums, transition_mode="drum_relay")
        self.assertTrue(passes_archetype_invariants(pair, clean_act, plan_drum, "drum_relay"))
        self.assertFalse(passes_archetype_invariants(pair, wide_drums, plan_drum, "drum_relay"))

        no_fx = StemAction(**{**clean_act.__dict__, "a_hpf_sweep": 0.1, "a_echo_throw": 0.1})
        plan_echo = build_stem_plan(pair, stems_a, stems_b, clean_act, transition_mode="filter_echo_out")
        self.assertTrue(passes_archetype_invariants(pair, clean_act, plan_echo, "filter_echo_out"))
        self.assertFalse(passes_archetype_invariants(pair, no_fx, plan_echo, "filter_echo_out"))

        loop_act = StemAction(**{**clean_act.__dict__, "loop_a_beats": 4.0})
        plan_loop = build_stem_plan(pair, stems_a, stems_b, loop_act, harmony_score=0.85, transition_mode="loop_riser")
        self.assertTrue(passes_archetype_invariants(pair, loop_act, plan_loop, "loop_riser", harmony_score=0.85))
        self.assertFalse(passes_archetype_invariants(pair, clean_act, plan_loop, "loop_riser", harmony_score=0.85))

        plan_break = build_stem_plan(pair, stems_a, stems_b, clean_act, tension_cut_beats=1.0, transition_mode="break_cut")
        self.assertTrue(passes_archetype_invariants(pair, clean_act, plan_break, "break_cut", tension_cut_beats=1.0))
        self.assertFalse(passes_archetype_invariants(pair, clean_act, plan_break, "break_cut", tension_cut_beats=0.0))

    def test_find_groove_bar_entry_rejects_two_bar_tag_and_keeps_four_bar_groove(self) -> None:
        sr = BEAT_TRACK_SR
        period_b = 0.5  # 120 BPM => 1 mesure = 2.0 s
        bar_sec = 4.0 * period_b
        total_bars = 16
        n = int(total_bars * bar_sec * sr)
        t_all = np.arange(n, dtype=np.float32) / sr

        def _kick_bar(
            start_bar: int,
            bars_len: int,
            out: np.ndarray,
            *,
            with_bass: bool = True,
            amp: float = 1.0,
        ) -> None:
            for beat in range(start_bar * 4, (start_bar + bars_len) * 4):
                pos = int(beat * period_b * sr)
                k_len = int(0.11 * sr)
                if pos + k_len < n:
                    kt = np.arange(k_len, dtype=np.float32) / sr
                    if with_bass:
                        out[pos : pos + k_len] += amp * 0.75 * np.sin(2.0 * np.pi * (48.0 + 70.0 * np.exp(-kt * 32.0)) * kt) * np.exp(-kt * 22.0)
                    # Percussion haute (> 180 Hz) sur chaque contretemps.
                    h_pos = pos + int(0.5 * period_b * sr)
                    h_len = int(0.03 * sr)
                    if h_pos + h_len < n:
                        ht = np.arange(h_len, dtype=np.float32) / sr
                        out[h_pos : h_pos + h_len] += amp * 0.45 * np.sin(2.0 * np.pi * 1900.0 * ht) * np.exp(-ht * 60.0)
            if with_bass:
                s = int(start_bar * bar_sec * sr)
                e = min(n, int((start_bar + bars_len) * bar_sec * sr))
                out[s:e] += amp * 0.30 * np.sin(2.0 * np.pi * 65.0 * t_all[s:e])

        # Cas 1 : tag/intro de 2 mesures (mesures 6-7) avant le drop (mesure 8) avec mesures 4-5 vides => reste à 16.0 s.
        sig_two_bar_tag = np.zeros(n, dtype=np.float32)
        _kick_bar(6, 2, sig_two_bar_tag, with_bass=True, amp=0.45)
        _kick_bar(8, 8, sig_two_bar_tag, with_bass=True, amp=1.0)
        entry_tag = _find_groove_bar_entry(sig_two_bar_tag, 0.0, period_b)
        self.assertGreaterEqual(entry_tag, 8.0 * bar_sec - 0.1)

        # Cas 2 : vraie intro rythmée carrée de 4 mesures (mesures 4-7) avant le drop à mesure 8 => recul à 8.0 s.
        sig_four_bar = np.zeros(n, dtype=np.float32)
        _kick_bar(4, 12, sig_four_bar, with_bass=True)
        entry_four = _find_groove_bar_entry(sig_four_bar, 0.0, period_b)
        self.assertAlmostEqual(entry_four, 4.0 * bar_sec, delta=0.1)

        # Cas 3 : 4 mesures de hi-hats seuls sans basse ni kick <= 180 Hz => refusé, reste sur le drop.
        sig_hats_only = np.zeros(n, dtype=np.float32)
        _kick_bar(4, 4, sig_hats_only, with_bass=False)
        _kick_bar(8, 8, sig_hats_only, with_bass=True)
        entry_hats = _find_groove_bar_entry(sig_hats_only, 0.0, period_b)
        self.assertGreaterEqual(entry_hats, 8.0 * bar_sec - 0.1)


if __name__ == "__main__":
    unittest.main()
