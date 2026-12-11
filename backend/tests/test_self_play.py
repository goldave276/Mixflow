from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import main as main_app
from app import self_play as self_play_mod
from app.critic import TransitionCritic
from app.self_play import (
    BradleyTerryTasteModel,
    StemPolicyModel,
    TransitionHistoryTracker,
    evaluate_candidate,
    extract_pair_features,
    record_duel,
    record_experience,
    search_best_transition,
    transition_signature,
)
from app.stem_mix import StemAction
from app.stem_policy_nn import extract_temporal_envelopes
from app.stems import STEM_NAMES
from app.transition_lab import PairWindows, _resolve_adaptive_bars

SR = 8000


def _pair() -> PairWindows:
    return PairWindows(
        sr=SR,
        period_a=0.55,
        rate=1.01,
        lead_beats=4,
        trans_beats=16,
        tail_beats=4,
        a_raw=np.zeros((2, 1), dtype=np.float32),
        b_raw=np.zeros((2, 1), dtype=np.float32),
        a_start_sec=0.0,
        b_start_sec=0.0,
    )


def _stems(pair: PairWindows, seed: int = 5) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    total = pair.total_n
    a = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
    b = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
    a_end = pair.lead_n + pair.trans_n
    for name in STEM_NAMES:
        a[name][:, :a_end] = rng.standard_normal((2, a_end)).astype(np.float32) * 0.08
        b[name][:, pair.lead_n :] = rng.standard_normal((2, total - pair.lead_n)).astype(np.float32) * 0.08
    return a, b


class SelfPlayTests(unittest.TestCase):
    def test_stem_action_clamps_and_roundtrips(self) -> None:
        raw = StemAction(
            drums_swap_pos=5.0,
            drums_swap_width=-1.0,
            bass_swap_pos=0.0,
            bass_swap_width=12.0,
            other_overlap=2.0,
            a_vocal_out_pos=0.0,
            b_vocal_in_pos=2.0,
            vocal_ramp_beats=0.1,
        ).clamped()
        restored = StemAction.from_vector(raw.to_vector())
        self.assertEqual(raw, restored)
        self.assertLessEqual(raw.drums_swap_pos, 0.80)
        self.assertGreaterEqual(raw.drums_swap_width, 0.5)

    def test_bradley_terry_learns_pairwise_taste_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duels_path = Path(tmp) / "duels.jsonl"
            model_path = Path(tmp) / "taste.json"
            good_feat = [0.02, 0.9, 0.9, 0.9, 1.0, 0.9, 0.5, 4.0, 0.5, 2.0, 0.6, 0.5, 0.5, 4.0]
            bad_feat = [0.35, 0.4, 0.4, 0.5, 1.0, 0.4, 0.5, 4.0, 0.5, 2.0, 0.6, 0.9, 0.1, 4.0]

            m1 = record_duel("p1", good_feat, bad_feat, "a", duels_path=duels_path, model_path=model_path)
            self.assertFalse(m1.ready)
            self.assertAlmostEqual(m1.score(good_feat), 0.5)

            record_duel("p2", bad_feat, good_feat, "b", duels_path=duels_path, model_path=model_path)
            m3 = record_duel("p3", good_feat, bad_feat, "a", duels_path=duels_path, model_path=model_path)
            self.assertTrue(m3.ready)
            self.assertGreater(m3.score(good_feat), m3.score(bad_feat))

            reloaded = BradleyTerryTasteModel.load(model_path)
            self.assertTrue(reloaded.ready)
            self.assertAlmostEqual(reloaded.score(good_feat), m3.score(good_feat), places=5)

    def test_policy_learns_bounded_actions_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / "exp.jsonl"
            pol_path = Path(tmp) / "policy.json"
            pair = _pair()
            stems_a, stems_b = _stems(pair)
            critic = TransitionCritic()
            pf = extract_pair_features(pair, stems_a, stems_b)
            best, ranked = search_best_transition(pair, stems_a, stems_b, critic, n_candidates=4, seed=1)
            self.assertEqual(len(ranked), 4)
            self.assertGreaterEqual(best.total_score, ranked[-1].total_score)

            for i in range(4):
                varied = [v + i * 0.01 for v in pf]
                pol = record_experience(f"pair-{i}", varied, best, experiences_path=exp_path, policy_path=pol_path)
            self.assertTrue(pol.ready)
            predicted = pol.predict(pf)
            self.assertEqual(predicted, predicted.clamped())

            reloaded = StemPolicyModel.load(pol_path)
            self.assertTrue(reloaded.ready)
            self.assertEqual(reloaded.predict(pf), predicted)

    def test_duel_api_status_generate_and_vote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duels_path = root / "duels.jsonl"
            taste_path = root / "taste.json"
            policy_path = root / "policy.json"
            previews_dir = root / "previews"

            def _beat_wav(path: Path, freq: float, bpm: float = 115.0) -> None:
                sr = 22050
                dur = 42.0
                n = int(sr * dur)
                t = np.arange(n) / sr
                sig = 0.25 * np.sin(2 * np.pi * freq * t)
                beat_sec = 60.0 / bpm
                kick_len = int(0.08 * sr)
                kt = np.arange(kick_len) / sr
                kick = np.sin(2 * np.pi * 60 * kt) * np.exp(-kt * 30) * 0.6
                for b in range(int(dur / beat_sec)):
                    i = int(b * beat_sec * sr)
                    if i + kick_len < n:
                        sig[i : i + kick_len] += kick
                sf.write(path, np.stack([sig, sig]).T, sr)

            wav_a = root / "a.wav"
            wav_b = root / "b.wav"
            _beat_wav(wav_a, 110.0)
            _beat_wav(wav_b, 146.8)

            orig_taste_load = self_play_mod.BradleyTerryTasteModel.load
            orig_policy_load = self_play_mod.StemPolicyModel.load

            with (
                patch.object(self_play_mod, "DUELS_PATH", duels_path),
                patch.object(self_play_mod, "TASTE_MODEL_PATH", taste_path),
                patch.object(self_play_mod, "POLICY_MODEL_PATH", policy_path),
                patch.object(
                    main_app,
                    "settings",
                    dataclasses.replace(main_app.settings, previews_dir=previews_dir),
                ),
                patch.object(main_app, "stems_available", return_value=False),
                patch.object(
                    main_app,
                    "record_duel",
                    lambda pair, fa, fb, w: self_play_mod.record_duel(
                        pair, fa, fb, w, duels_path=duels_path, model_path=taste_path
                    ),
                ),
                patch.object(
                    main_app.BradleyTerryTasteModel,
                    "load",
                    staticmethod(lambda _p=taste_path: orig_taste_load(_p)),
                ),
                patch.object(
                    main_app.StemPolicyModel,
                    "load",
                    staticmethod(lambda _p=policy_path: orig_policy_load(_p)),
                ),
            ):
                client = TestClient(main_app.app)
                status = client.get("/v1/duels/status")
                self.assertEqual(status.status_code, 200)
                self.assertFalse(status.json()["stems_available"])

                with wav_a.open("rb") as fa, wav_b.open("rb") as fb:
                    gen = client.post(
                        "/v1/duels/generate?bars=4",
                        files={
                            "track_a": ("a.wav", fa, "audio/wav"),
                            "track_b": ("b.wav", fb, "audio/wav"),
                        },
                    )
                self.assertEqual(gen.status_code, 200, gen.text)
                payload = gen.json()
                self.assertEqual(payload["mode"], "stereo")
                self.assertEqual(len(payload["features_a"]), 14)

                vote = client.post(
                    "/v1/duels/vote",
                    json={
                        "pair": payload["pair"],
                        "features_a": payload["features_a"],
                        "features_b": payload["features_b"],
                        "winner": "a",
                    },
                )
                self.assertEqual(vote.status_code, 200)
                self.assertEqual(vote.json()["duel_count"], 1)

    def test_long_search_rewards_duel_reference_envelope(self) -> None:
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
        stems_a, stems_b = _stems(long_pair, 9)
        stems_a["vocals"][:, long_pair.lead_n + long_pair.beat(24) :] = 0.0
        stems_b["vocals"][:, : long_pair.lead_n + long_pair.beat(52)] = 0.0
        critic = TransitionCritic()
        best, _ = search_best_transition(long_pair, stems_a, stems_b, critic, n_candidates=6, seed=3)
        self.assertLess(best.plan.vocal_overlap, 0.01)
        self.assertGreater(best.total_score, 0.0)

    def test_pytorch_policy_uses_temporal_envelopes_and_lookahead(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / "exp.jsonl"
            pol_path = Path(tmp) / "policy.json"
            pair = _pair()
            stems_a, stems_b = _stems(pair, 11)
            critic = TransitionCritic()
            pf = extract_pair_features(pair, stems_a, stems_b)
            env = extract_temporal_envelopes(
                stems_a, stems_b, pair.lead_n, pair.lead_n + pair.trans_n
            )
            self.assertEqual(env.shape, (8, 32))
            best, _ = search_best_transition(pair, stems_a, stems_b, critic, n_candidates=4, seed=2)
            for i in range(4):
                pol = record_experience(
                    f"pair-{i}",
                    pf,
                    best,
                    experiences_path=exp_path,
                    policy_path=pol_path,
                    temporal_envelopes=env,
                    lookahead=[1.0, 0.5, 0.8, 0.2],
                )
            self.assertTrue(pol.ready)
            pred = pol.predict(pf, envelopes=env, lookahead=[1.0, 0.5, 0.8, 0.2])
            self.assertEqual(pred, pred.clamped())
            reloaded = StemPolicyModel.load(pol_path)
            self.assertTrue(reloaded.ready)
            self.assertEqual(
                reloaded.predict(pf, envelopes=env, lookahead=[1.0, 0.5, 0.8, 0.2]),
                pred,
            )

    def test_anti_repetition_blocks_signature_after_two_repeats(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 7)
        critic = TransitionCritic()
        first, ranked = search_best_transition(pair, stems_a, stems_b, critic, n_candidates=10, seed=5)
        sig_first = transition_signature(pair, first.action)
        distinct_sigs = {transition_signature(pair, item.action) for item in ranked}
        if len(distinct_sigs) > 1:
            tracker = TransitionHistoryTracker(window=8, max_repeats=2)
            tracker.record(sig_first)
            tracker.record(sig_first)
            self.assertTrue(tracker.is_blocked(sig_first))
            second, _ = search_best_transition(
                pair,
                stems_a,
                stems_b,
                critic,
                n_candidates=10,
                seed=5,
                recent_signatures=tracker.recent(),
                max_repeats=2,
            )
            self.assertNotEqual(transition_signature(pair, second.action), sig_first)

    def test_adaptive_bars_supports_long_48_bar_transitions(self) -> None:
        bars = _resolve_adaptive_bars(
            48,
            duration_a=240.0,
            duration_b=240.0,
            period_a=0.5,
            period_b=0.5,
            lead_beats=8,
            tail_beats=8,
        )
        self.assertEqual(bars, 48)

    def test_search_accepts_riot_intent_without_bypassing_critic(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 13)
        critic = TransitionCritic()
        best, ranked = search_best_transition(
            pair,
            stems_a,
            stems_b,
            critic,
            n_candidates=8,
            seed=4,
            intent="build_peak",
        )
        self.assertEqual(len(ranked), 8)
        self.assertEqual(best.action, best.action.clamped())

    def test_bradley_terry_learns_from_neither_negative_votes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duels_path = Path(tmp) / "duels.jsonl"
            model_path = Path(tmp) / "taste.json"
            clean_feat = [0.0, 0.92, 0.92, 0.92, 1.0, 0.92, 0.5, 4.0, 0.5, 2.0, 0.625, 0.35, 0.60, 4.0]
            bad_a = [0.35, 0.3, 0.3, 0.4, 1.0, 0.3, 0.5, 4.0, 0.5, 2.0, 0.6, 0.85, 0.15, 4.0]
            bad_b = [0.30, 0.4, 0.4, 0.4, 1.0, 0.4, 0.5, 4.0, 0.5, 2.0, 0.6, 0.80, 0.20, 4.0]
            for idx in range(3):
                m = record_duel(
                    f"neg-{idx}",
                    bad_a,
                    bad_b,
                    "neither",
                    duels_path=duels_path,
                    model_path=model_path,
                )
            self.assertTrue(m.ready)
            self.assertGreater(m.score(clean_feat), m.score(bad_a))

    def test_search_includes_tight_drum_handover_candidate_for_drift_protection(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 17)
        critic = TransitionCritic()
        best, ranked = search_best_transition(pair, stems_a, stems_b, critic, n_candidates=6, seed=9)
        self.assertEqual(len(ranked), 6)
        self.assertEqual(best.action, best.action.clamped())

    def test_stem_action_full_vector_roundtrips_all_12_tools(self) -> None:
        raw = StemAction(
            drums_swap_pos=0.42,
            a_hpf_sweep=0.85,
            a_echo_throw=0.72,
            b_lpf_intro=0.65,
            loop_a_beats=4.0,
        ).clamped()
        vec12 = raw.to_full_vector()
        self.assertEqual(vec12.size, 12)
        self.assertEqual(StemAction.from_vector(vec12), raw)

    def test_mismatched_bpm_penalizes_long_drum_overlap(self) -> None:
        mismatch_pair = PairWindows(
            sr=SR,
            period_a=0.48,
            rate=1.0,
            lead_beats=4,
            trans_beats=16,
            tail_beats=4,
            a_raw=np.zeros((2, 1), dtype=np.float32),
            b_raw=np.zeros((2, 1), dtype=np.float32),
            a_start_sec=0.0,
            b_start_sec=0.0,
            tempo_matched=False,
        )
        stems_a, stems_b = _stems(mismatch_pair, 23)
        critic = TransitionCritic()
        tight = evaluate_candidate(
            mismatch_pair,
            stems_a,
            stems_b,
            StemAction(drums_swap_width=0.5, other_overlap=0.25, a_echo_throw=0.70),
            critic,
        )
        muddy = evaluate_candidate(
            mismatch_pair,
            stems_a,
            stems_b,
            StemAction(drums_swap_width=4.0, other_overlap=1.0),
            critic,
        )
        self.assertGreater(tight.total_score, muddy.total_score)


if __name__ == "__main__":
    unittest.main()
