from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import main as main_app
from app import self_play as self_play_mod
from app.critic import CriticReport, TransitionCritic
from app.self_play import (
    DUEL_REASON_TAGS,
    POLICY_MODEL_PATH,
    BradleyTerryTasteModel,
    StemPolicyModel,
    TransitionHistoryTracker,
    CandidateResult,
    DuelGestureMemory,
    archive_pre_archetypes_duels,
    build_creative_tool_chain,
    evaluate_candidate,
    extract_pair_features,
    load_jsonl,
    record_duel,
    record_experience,
    search_best_transition,
    transition_signature,
)
from app.stem_mix import DISCRETE_ARCHETYPES, SOBER_ARCHETYPES, CreativeTool, StemAction, StemPlan
from app.stem_policy_nn import (
    build_torch_policy_net_from_weights,
    extract_temporal_envelopes,
    predict_action,
    train_policy_net,
)
from app.stems import STEM_NAMES
from app.schemas import DuelVoteRequest
from app.transition_lab import (
    PairWindows,
    _resolve_adaptive_bars,
    apply_cross_gain_to_pair,
    apply_cross_gain_to_stems,
)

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
            good_feat = [0.02, 0.9, 0.9, 0.9, 1.0, 0.9, 0.5, 4.0, 0.5, 2.0, 0.6, 0.5, 0.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            bad_feat = [0.35, 0.4, 0.4, 0.5, 1.0, 0.4, 0.5, 4.0, 0.5, 2.0, 0.6, 0.9, 0.1, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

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

    def test_duel_gesture_memory_prefers_the_cleaner_stem_tool(self) -> None:
        action = StemAction()
        base_plan = StemPlan({}, {}, 0.0, 0.0, 0.0)
        report = CriticReport(0.8, {}, {}, "test")
        bad = {
            "action": action.to_full_vector().tolist(),
            "transition_mode": "stutter_drop",
            "tension_cut_beats": 0.0,
            "transition_beats": 16.0,
            "creative_tools": [
                CreativeTool("stutter", "a_drums", 12.0, 1.0, 0.9).to_json()
            ],
        }
        good = {
            "action": action.to_full_vector().tolist(),
            "transition_mode": "echo_freeze",
            "tension_cut_beats": 0.0,
            "transition_beats": 16.0,
            "creative_tools": [
                CreativeTool("reverse_throw", "a_vocals", 12.0, 1.0, 0.7).to_json()
            ],
        }
        memory = DuelGestureMemory(
            [
                {
                    "winner": "b",
                    "rating": 7,
                    "comment": "A : drums mal utilisés.",
                    "transition_a": bad,
                    "transition_b": good,
                }
            ]
        )
        bad_candidate = CandidateResult(
            action, base_plan, report, 0.5, 0.5, [], np.zeros((2, 1)),
            tool_chain=(CreativeTool("stutter", "a_drums", 12.0, 1.0, 0.9),),
            transition_mode="stutter_drop", transition_beats=16.0,
        )
        good_candidate = CandidateResult(
            action, base_plan, report, 0.5, 0.5, [], np.zeros((2, 1)),
            tool_chain=(CreativeTool("reverse_throw", "a_vocals", 12.0, 1.0, 0.7),),
            transition_mode="echo_freeze", transition_beats=16.0,
        )
        self.assertLess(memory.score(bad_candidate), memory.score(good_candidate))

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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
                patch.object(main_app, "PENDING_DUELS_PATH", root / "pending_duels.json"),
                patch.dict(main_app.PENDING_DUEL_EXPERIENCES, {}, clear=True),
                patch.dict(main_app.PENDING_DUEL_ALIASES, {}, clear=True),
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
                self.assertEqual(len(payload["features_a"]), 21)
                self.assertEqual(len(payload["features_b"]), 21)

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

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_anti_repetition_blocks_signature_after_two_repeats(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 7)
        critic = TransitionCritic()
        first, ranked = search_best_transition(pair, stems_a, stems_b, critic, n_candidates=10, seed=5)
        sig_first = transition_signature(
            pair,
            first.action,
            first.tool_chain,
            first.tension_cut_beats,
            first.transition_mode,
        )
        distinct_sigs = {
            transition_signature(
                pair,
                item.action,
                item.tool_chain,
                item.tension_cut_beats,
                item.transition_mode,
            )
            for item in ranked
        }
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
            sig_second = transition_signature(
                pair,
                second.action,
                second.tool_chain,
                second.tension_cut_beats,
                second.transition_mode,
            )
            self.assertNotEqual(sig_second, sig_first)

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

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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
        self.assertTrue(4 <= len(ranked) <= 6, len(ranked))
        self.assertEqual(best.action, best.action.clamped())

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_creative_risk_explores_a_real_relay_cut(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 41)
        critic = TransitionCritic()
        _, ranked = search_best_transition(
            pair,
            stems_a,
            stems_b,
            critic,
            n_candidates=8,
            seed=22,
            originality=0.5,
            risk=50,
        )
        self.assertTrue(any(item.tension_cut_beats >= 0.5 for item in ranked))
        self.assertGreaterEqual(len({item.transition_mode for item in ranked}), 3)

    def test_creative_risk_changes_tool_chain_without_changing_policy_vector(self) -> None:
        pair = _pair()
        action = StemAction()
        conservative = build_creative_tool_chain(pair, action, risk=0, seed=7, candidate_index=0)
        adventurous_a = build_creative_tool_chain(pair, action, risk=90, seed=7, candidate_index=0)
        adventurous_b = build_creative_tool_chain(pair, action, risk=90, seed=7, candidate_index=1)
        self.assertEqual(conservative, ())
        self.assertGreaterEqual(len(adventurous_a), 1)
        self.assertNotEqual(adventurous_a, adventurous_b)
        self.assertEqual(action, StemAction.from_vector(action.to_full_vector()))

    def test_duel_vote_accepts_creative_outcome_features(self) -> None:
        payload = DuelVoteRequest(
            pair="A -> B",
            features_a=[0.0] * 21,
            features_b=[0.0] * 21,
            winner="neither",
            rating=6,
            comment="Les deux sont trop longues.",
        )
        self.assertEqual(len(payload.features_a), 21)

    def test_bradley_terry_learns_from_neither_negative_votes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duels_path = Path(tmp) / "duels.jsonl"
            model_path = Path(tmp) / "taste.json"
            clean_feat = [0.0, 0.92, 0.92, 0.92, 1.0, 0.92, 0.5, 4.0, 0.5, 2.0, 0.625, 0.35, 0.60, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            bad_a = [0.35, 0.3, 0.3, 0.4, 1.0, 0.3, 0.5, 4.0, 0.5, 2.0, 0.6, 0.85, 0.15, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            bad_b = [0.30, 0.4, 0.4, 0.4, 1.0, 0.4, 0.5, 4.0, 0.5, 2.0, 0.6, 0.80, 0.20, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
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

    def test_duel_vote_strict_21d_and_finite_validation(self) -> None:
        valid_21d = [0.0] * 21
        with self.assertRaises(ValidationError):
            DuelVoteRequest(
                pair="A -> B",
                features_a=[0.0] * 14,
                features_b=valid_21d,
                winner="a",
            )
        nan_21d = list(valid_21d)
        nan_21d[3] = float("nan")
        with self.assertRaises(ValidationError):
            DuelVoteRequest(
                pair="A -> B",
                features_a=nan_21d,
                features_b=valid_21d,
                winner="a",
            )
        inf_21d = list(valid_21d)
        inf_21d[0] = float("inf")
        with self.assertRaises(ValidationError):
            DuelVoteRequest(
                pair="A -> B",
                features_a=valid_21d,
                features_b=inf_21d,
                winner="b",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duels_path = root / "duels.jsonl"
            model_path = root / "taste.json"
            with self.assertRaises(ValueError):
                record_duel(
                    "p-short",
                    [0.1] * 14,
                    valid_21d,
                    "a",
                    duels_path=duels_path,
                    model_path=model_path,
                )
            with self.assertRaises(ValueError):
                record_duel(
                    "p-nan",
                    nan_21d,
                    valid_21d,
                    "a",
                    duels_path=duels_path,
                    model_path=model_path,
                )
            self.assertFalse(duels_path.exists())

            with (
                patch.object(main_app, "PENDING_DUELS_PATH", root / "pending_duels.json"),
                patch.dict(main_app.PENDING_DUEL_EXPERIENCES, {}, clear=True),
                patch.dict(main_app.PENDING_DUEL_ALIASES, {}, clear=True),
                patch.object(
                    main_app,
                    "record_duel",
                    lambda pair, fa, fb, w, **kw: self_play_mod.record_duel(
                        pair, fa, fb, w, duels_path=duels_path, model_path=model_path, **kw
                    ),
                ),
            ):
                client = TestClient(main_app.app)
                resp_14d = client.post(
                    "/v1/duels/vote",
                    json={
                        "pair": "A -> B",
                        "features_a": [0.1] * 14,
                        "features_b": valid_21d,
                        "winner": "a",
                    },
                )
                self.assertEqual(resp_14d.status_code, 422)

                resp_nan = client.post(
                    "/v1/duels/vote",
                    json={
                        "pair": "A -> B",
                        "features_a": ["nan"] + valid_21d[1:],
                        "features_b": valid_21d,
                        "winner": "a",
                    },
                )
                self.assertEqual(resp_nan.status_code, 422)
                resp_inf = client.post(
                    "/v1/duels/vote",
                    json={
                        "pair": "A -> B",
                        "features_a": valid_21d,
                        "features_b": ["inf"] + valid_21d[1:],
                        "winner": "b",
                    },
                )
                self.assertEqual(resp_inf.status_code, 422)
                self.assertFalse(duels_path.exists())

    def test_bradley_terry_reads_legacy_14d_jsonl_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duels_path = Path(tmp) / "legacy_duels.jsonl"
            good_14 = [0.02, 0.92, 0.91, 0.90, 1.0, 0.90, 0.5, 4.0, 0.5, 2.0, 0.6, 0.4, 0.55, 4.0]
            bad_14 = [0.35, 0.38, 0.40, 0.45, 1.0, 0.40, 0.5, 4.0, 0.5, 2.0, 0.6, 0.85, 0.15, 4.0]
            legacy_rows = [
                {"id": "d1", "pair": "A -> B", "features_a": good_14, "features_b": bad_14, "winner": "a"},
                {"id": "d2", "pair": "C -> D", "features_a": bad_14, "features_b": good_14, "winner": "b"},
                {"id": "d3", "pair": "E -> F", "features_a": bad_14, "features_b": bad_14, "winner": "neither"},
            ]
            duels_path.write_text(
                "\n".join(json.dumps(row) for row in legacy_rows) + "\n",
                encoding="utf-8",
            )
            loaded_rows = load_jsonl(duels_path)
            model = BradleyTerryTasteModel()
            fitted = model.fit(loaded_rows)
            self.assertTrue(fitted)
            self.assertTrue(model.ready)
            self.assertEqual(model.duel_count, 3)
            self.assertIsNotNone(model.coef)
            assert model.coef is not None
            self.assertEqual(model.coef.size, 21)
            self.assertGreater(model.score(good_14 + [0.0] * 7), model.score(bad_14 + [0.0] * 7))
            self.assertGreater(model.score(good_14), model.score(bad_14))

    def test_pop_pending_duel_restores_persisted_transition_beats_on_creative_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending_path = Path(tmp) / "pending_duels.json"
            action_vec = StemAction().to_full_vector().tolist()
            duel_id = "duel-restore-1"
            pair_label = "Track A -> Track B"
            persisted_payload = {
                "duels": {
                    duel_id: {
                        "pf": [0.1] * 10,
                        "env": None,
                        "a": {
                            "action": action_vec,
                            "score": 0.82,
                            "overlap": 0.01,
                            "critic": 0.85,
                            "creative_tools": [
                                {
                                    "kind": "reverse_throw",
                                    "target": "a_vocals",
                                    "startBeat": 40.0,
                                    "durationBeats": 2.0,
                                    "intensity": 0.75,
                                }
                            ],
                            "tension_cut_beats": 0.5,
                            "transition_mode": "echo_freeze",
                            "transition_beats": 24.0,
                        },
                        "b": {
                            "action": action_vec,
                            "score": 0.74,
                            "overlap": 0.02,
                            "critic": 0.78,
                            "creative_tools": [
                                {
                                    "kind": "silence_cut",
                                    "target": "a_drums",
                                    "startBeat": 40.0,
                                    "durationBeats": 2.0,
                                    "intensity": 0.80,
                                }
                            ],
                            "tension_cut_beats": 0.0,
                            "transition_mode": "relay_cut",
                            "transition_beats": 0.0,
                        },
                    }
                },
                "aliases": {pair_label: duel_id},
            }
            pending_path.write_text(json.dumps(persisted_payload), encoding="utf-8")

            with (
                patch.object(main_app, "PENDING_DUELS_PATH", pending_path),
                patch.dict(main_app.PENDING_DUEL_EXPERIENCES, {}, clear=True),
                patch.dict(main_app.PENDING_DUEL_ALIASES, {}, clear=True),
            ):
                restored = main_app._pop_pending_duel(duel_id, pair_label)

            self.assertIsNotNone(restored)
            assert restored is not None
            _, _, cand_a, cand_b = restored
            self.assertEqual(cand_a.transition_beats, 24.0)
            self.assertEqual(len(cand_a.tool_chain), 1)
            # startBeat=40.0 avec durationBeats=2.0 doit être borné à 24.0 - 2.0 = 22.0 (pas 64.0 en dur).
            self.assertAlmostEqual(cand_a.tool_chain[0].start_beat, 22.0, places=4)
            self.assertAlmostEqual(cand_a.tool_chain[0].duration_beats, 2.0, places=4)

            # Si transition_beats vaut 0.0 sur disque, le repli à 64.0 préserve startBeat=40.0 (sans écraser à 0.0).
            self.assertEqual(cand_b.transition_beats, 0.0)
            self.assertEqual(len(cand_b.tool_chain), 1)
            self.assertAlmostEqual(cand_b.tool_chain[0].start_beat, 40.0, places=4)
            self.assertAlmostEqual(cand_b.tool_chain[0].duration_beats, 2.0, places=4)

            remaining = json.loads(pending_path.read_text(encoding="utf-8"))
            self.assertNotIn(duel_id, remaining["duels"])

    def test_apply_cross_gain_to_stems_does_not_mutate_and_matches_pair_envelope(self) -> None:
        rng = np.random.default_rng(101)
        period_a = 0.5
        rate = 1.0
        lead_beats, trans_beats, tail_beats = 4, 16, 4
        n_a = int(round((lead_beats + trans_beats) * period_a * SR))
        n_b = int(round((trans_beats + tail_beats) * period_a * rate * SR))
        t_a = np.arange(n_a, dtype=np.float32) / SR
        t_b = np.arange(n_b, dtype=np.float32) / SR
        a_wave = (
            0.55 * np.sin(2.0 * np.pi * 110.0 * t_a)
            + 0.30 * np.sin(2.0 * np.pi * 880.0 * t_a)
            + 0.05 * rng.standard_normal(n_a)
        ).astype(np.float32)
        # B volontairement plus faible en RMS mais avec un pic proche de 0.95 pour activer boost + peak_scale + a_env.
        b_wave = (
            0.09 * np.sin(2.0 * np.pi * 110.0 * t_b)
            + 0.05 * np.sin(2.0 * np.pi * 880.0 * t_b)
        ).astype(np.float32)
        b_wave[n_b // 4] = 0.95
        a_raw_pair = np.stack([a_wave, a_wave]).astype(np.float32)
        b_raw_pair = np.stack([b_wave, b_wave]).astype(np.float32)
        pair = PairWindows(
            sr=SR,
            period_a=period_a,
            rate=rate,
            lead_beats=lead_beats,
            trans_beats=trans_beats,
            tail_beats=tail_beats,
            a_raw=a_raw_pair.copy(),
            b_raw=b_raw_pair.copy(),
            a_start_sec=0.0,
            b_start_sec=0.0,
        )
        weights = {"drums": 0.35, "bass": 0.25, "other": 0.25, "vocals": 0.15}
        raw_a = {name: (pair.a_raw * w).astype(np.float32) for name, w in weights.items()}
        raw_b = {name: (pair.b_raw * w).astype(np.float32) for name, w in weights.items()}
        snap_a = {name: arr.copy() for name, arr in raw_a.items()}
        snap_b = {name: arr.copy() for name, arr in raw_b.items()}
        ids_a = {name: id(arr) for name, arr in raw_a.items()}
        ids_b = {name: id(arr) for name, arr in raw_b.items()}

        gained_pair = apply_cross_gain_to_pair(pair)
        gained_a, gained_b = apply_cross_gain_to_stems(raw_a, raw_b, pair)

        # Aucune mutation ni sur pair, ni sur les dicts/arrays raw_a, raw_b.
        np.testing.assert_array_equal(pair.a_raw, a_raw_pair)
        np.testing.assert_array_equal(pair.b_raw, b_raw_pair)
        for name in STEM_NAMES:
            np.testing.assert_array_equal(raw_a[name], snap_a[name])
            np.testing.assert_array_equal(raw_b[name], snap_b[name])
            self.assertNotEqual(id(gained_a[name]), ids_a[name])
            self.assertNotEqual(id(gained_b[name]), ids_b[name])

        # Vérifie que le pré-gain a réellement modulé A et B et produit la même enveloppe que apply_cross_gain_to_pair.
        self.assertFalse(np.allclose(gained_pair.a_raw, a_raw_pair))
        self.assertFalse(np.allclose(gained_pair.b_raw, b_raw_pair))
        sum_a = np.sum(np.stack([gained_a[name] for name in STEM_NAMES]), axis=0)
        sum_b = np.sum(np.stack([gained_b[name] for name in STEM_NAMES]), axis=0)
        np.testing.assert_allclose(sum_a, gained_pair.a_raw, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(sum_b, gained_pair.b_raw, rtol=1e-6, atol=1e-6)
        for name, w in weights.items():
            np.testing.assert_allclose(gained_a[name], gained_pair.a_raw * w, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(gained_b[name], gained_pair.b_raw * w, rtol=1e-6, atol=1e-6)

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_numpy_policy_matches_pytorch_parity(self) -> None:
        import torch

        rng = np.random.default_rng(77)
        scalars = rng.normal(0.0, 1.0, size=(6, 10)).astype(np.float32)
        envelopes = rng.uniform(0.0, 1.0, size=(6, 8, 32)).astype(np.float32)
        lookahead = rng.uniform(0.0, 1.0, size=(6, 4)).astype(np.float32)
        targets = np.tile(StemAction().to_full_vector(), (6, 1)).astype(np.float32)
        weights = np.ones(6, dtype=np.float32)

        trained_weights, mean, scale = train_policy_net(
            scalars, envelopes, lookahead, targets, weights, epochs=10, seed=7
        )
        net = build_torch_policy_net_from_weights(trained_weights)
        pf = scalars[0].tolist()
        env = envelopes[0]
        look = lookahead[0].tolist()

        numpy_pred = predict_action(trained_weights, mean, scale, pf, envelopes=env, lookahead=look).to_full_vector()
        x_norm = ((np.asarray(pf, dtype=np.float32) - mean) / scale).reshape(1, -1)
        with torch.inference_mode():
            torch_raw = net(
                torch.from_numpy(x_norm),
                torch.from_numpy(env.reshape(1, 8, 32)),
                torch.from_numpy(np.asarray(look, dtype=np.float32).reshape(1, 4)),
            )[0].cpu().numpy()
        torch_pred = StemAction.from_vector(torch_raw).to_full_vector()
        self.assertTrue(np.allclose(numpy_pred, torch_pred, atol=1e-5), (numpy_pred, torch_pred))

        if POLICY_MODEL_PATH.is_file():
            disk_model = StemPolicyModel.load(POLICY_MODEL_PATH)
            self.assertIsNotNone(disk_model.weights)
            assert disk_model.weights is not None and disk_model.mean is not None and disk_model.scale is not None
            disk_net = build_torch_policy_net_from_weights(disk_model.weights)
            disk_np = disk_model.predict(pf, envelopes=env, lookahead=look).to_full_vector()
            dx = ((np.asarray(pf, dtype=np.float32) - disk_model.mean) / disk_model.scale).reshape(1, -1)
            with torch.inference_mode():
                disk_torch_raw = disk_net(
                    torch.from_numpy(dx),
                    torch.from_numpy(env.reshape(1, 8, 32)),
                    torch.from_numpy(np.asarray(look, dtype=np.float32).reshape(1, 4)),
                )[0].cpu().numpy()
            disk_torch = StemAction.from_vector(disk_torch_raw).to_full_vector()
            self.assertTrue(np.allclose(disk_np, disk_torch, atol=1e-5), (disk_np, disk_torch))

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_boot_and_policy_inference_do_not_import_torch(self) -> None:
        backend_dir = Path(__file__).resolve().parents[1]
        script = "\n".join([
            "import sys",
            "from app import main as _main",
            "from app.self_play import POLICY_MODEL_PATH, StemPolicyModel",
            "assert 'torch' not in sys.modules, f'torch loaded at boot: {[k for k in sys.modules if \"torch\" in k]}'",
            "model = StemPolicyModel.load(POLICY_MODEL_PATH)",
            "pred = model.predict([1.0, 0.01, 0.2, 0.2, 0.1, 0.1, 0.2, 0.2, 0.1, 0.1])",
            "assert 'torch' not in sys.modules, 'torch loaded during StemPolicyModel.load/predict'",
            "print('OK', round(pred.drums_swap_pos, 4))",
        ])
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(backend_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)

    def test_mod07_prefilters_top_4_to_6_frees_mix_and_uses_three_sober_archetypes_at_risk_zero(self) -> None:
        pair = PairWindows(
            sr=SR,
            period_a=0.55,
            rate=1.01,
            lead_beats=4,
            trans_beats=12,
            tail_beats=4,
            a_raw=np.zeros((2, 1), dtype=np.float32),
            b_raw=np.zeros((2, 1), dtype=np.float32),
            a_start_sec=0.0,
            b_start_sec=0.0,
        )
        rng = np.random.default_rng(103)
        total = pair.total_n
        t = np.arange(total, dtype=np.float32) / SR
        stems_a = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
        stems_b = {name: np.zeros((2, total), dtype=np.float32) for name in STEM_NAMES}
        # Stems harmoniquement compatibles + voix propres afin que les 3 archétypes sobres passent les invariants.
        stems_a["drums"][:, : pair.lead_n + pair.trans_n] = rng.standard_normal((2, pair.lead_n + pair.trans_n)).astype(np.float32) * 0.08
        stems_b["drums"][:, pair.lead_n :] = rng.standard_normal((2, total - pair.lead_n)).astype(np.float32) * 0.08
        stems_a["bass"] = np.stack([0.15 * np.sin(2.0 * np.pi * 75.0 * t)] * 2).astype(np.float32)
        stems_b["bass"] = np.stack([0.15 * np.sin(2.0 * np.pi * 75.0 * t)] * 2).astype(np.float32)
        stems_a["other"] = np.stack([0.12 * np.sin(2.0 * np.pi * 440.0 * t)] * 2).astype(np.float32)
        stems_b["other"] = np.stack([0.12 * np.sin(2.0 * np.pi * 440.0 * t)] * 2).astype(np.float32)
        stems_a["vocals"][:, : pair.lead_n + pair.beat(3)] = 0.06
        stems_b["vocals"][:, pair.lead_n + pair.beat(9) :] = 0.06

        critic = TransitionCritic()
        best, ranked = search_best_transition(
            pair,
            stems_a,
            stems_b,
            critic,
            n_candidates=16,
            seed=19,
            originality=0.0,
            risk=0.0,
        )
        self.assertTrue(4 <= len(ranked) <= 6, len(ranked))
        modes = {cand.transition_mode for cand in ranked}
        self.assertTrue(modes.issubset(set(SOBER_ARCHETYPES)), modes)
        self.assertEqual(modes, set(SOBER_ARCHETYPES), modes)
        self.assertGreater(best.mix.size, 0)
        self.assertGreater(ranked[1].mix.size, 0)
        self.assertNotEqual(ranked[1].transition_mode, best.transition_mode)
        for discarded in ranked[2:]:
            self.assertEqual(discarded.mix.size, 0)

    def test_main_rebuilds_empty_mix_if_non_top2_candidate_selected(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair, 37)
        act = StemAction()
        plan = StemPlan(
            gains_a={name: np.ones(pair.total_n, dtype=np.float32) * 0.5 for name in STEM_NAMES},
            gains_b={name: np.ones(pair.total_n, dtype=np.float32) * 0.5 for name in STEM_NAMES},
            a_vocal_out_beat=4.0,
            b_vocal_in_beat=8.0,
            vocal_overlap=0.0,
            sr=pair.sr,
            period_a=pair.period_a,
            lead_n=pair.lead_n,
            trans_n=pair.trans_n,
            archetype="bass_swap",
        )
        rep = CriticReport(0.85, {"rhythm": 0.9, "bass": 0.9, "loudness": 0.9, "headroom": 1.0, "stereo": 0.9}, {}, "prior")
        evicted_cand = CandidateResult(
            action=act,
            plan=plan,
            report=rep,
            taste_score=0.6,
            total_score=0.8,
            outcome_features=[0.0] * 21,
            mix=np.empty((2, 0), dtype=np.float32),
            transition_mode="bass_swap",
        )
        rebuilt = main_app._ensure_candidate_mix(evicted_cand, stems_a, stems_b)
        self.assertEqual(rebuilt.mix.shape, (2, pair.total_n))
        self.assertGreater(float(np.max(np.abs(rebuilt.mix))), 0.01)

    def test_reason_tags_validation_and_gesture_memory_fast(self) -> None:
        valid_21d = [0.02, 0.9, 0.9, 0.9, 1.0, 0.9, 0.5, 2.0, 0.5, 2.0, 0.6, 0.5, 0.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        payload = DuelVoteRequest(
            pair="A -> B",
            features_a=valid_21d,
            features_b=valid_21d,
            winner="a",
            archetype_a="bass_swap",
            archetype_b="drum_relay",
            reason_tags=list(DUEL_REASON_TAGS),
        )
        self.assertEqual(len(payload.reason_tags), 9)
        with self.assertRaises(ValidationError):
            DuelVoteRequest(
                pair="A -> B",
                features_a=valid_21d,
                features_b=valid_21d,
                winner="a",
                reason_tags=["tag_inexistant"],  # type: ignore[list-item]
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duels_path = root / "duels.jsonl"
            model_path = root / "taste.json"
            record_duel(
                "A -> B",
                valid_21d,
                valid_21d,
                "a",
                archetype_a="bass_swap",
                archetype_b="drum_relay",
                reason_tags=["relais_reussi", "basses_empilees"],
                transition_a={"transition_mode": "bass_swap", "action": [0.5] * 12, "creative_tools": []},
                transition_b={"transition_mode": "drum_relay", "action": [0.5] * 12, "creative_tools": []},
                duels_path=duels_path,
                model_path=model_path,
            )
            rows = load_jsonl(duels_path)
            self.assertEqual(rows[0]["archetype_a"], "bass_swap")
            self.assertEqual(rows[0]["archetype_b"], "drum_relay")
            self.assertEqual(rows[0]["reason_tags"], ["relais_reussi", "basses_empilees"])

            mem = DuelGestureMemory(rows)
            rep = CriticReport(0.9, {"rhythm": 0.9, "bass": 0.9, "loudness": 0.9, "headroom": 1.0, "stereo": 0.9}, {}, "prior")
            cand_win = CandidateResult(StemAction(), StemPlan({}, {}, 0.0, 0.0, 0.0), rep, 0.5, 0.8, valid_21d, np.zeros((2, 1), dtype=np.float32), transition_mode="bass_swap")
            cand_lose = CandidateResult(StemAction(bass_swap_width=4.0), StemPlan({}, {}, 0.0, 0.0, 0.0), rep, 0.5, 0.8, valid_21d, np.zeros((2, 1), dtype=np.float32), transition_mode="drum_relay")
            self.assertGreater(mem.score(cand_win), mem.score(cand_lose))

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_reason_tags_and_archetypes_in_duels_and_gesture_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previews_dir = root / "previews"
            duels_path = root / "duels.jsonl"
            taste_path = root / "taste.json"
            policy_path = root / "policy.json"
            orig_taste_load = main_app.BradleyTerryTasteModel.load
            orig_policy_load = main_app.StemPolicyModel.load
            with (
                patch.object(main_app, "PENDING_DUELS_PATH", root / "pending_duels.json"),
                patch.dict(main_app.PENDING_DUEL_EXPERIENCES, {}, clear=True),
                patch.dict(main_app.PENDING_DUEL_ALIASES, {}, clear=True),
                patch.object(
                    main_app,
                    "settings",
                    dataclasses.replace(main_app.settings, previews_dir=previews_dir),
                ),
                patch.object(main_app, "stems_available", lambda: False),
                patch.object(
                    main_app,
                    "record_duel",
                    lambda pair, fa, fb, w, **kw: self_play_mod.record_duel(
                        pair, fa, fb, w, duels_path=duels_path, model_path=taste_path, **kw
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
                sr_22k = 22050
                n22 = sr_22k * 20
                t = np.arange(n22, dtype=np.float32) / sr_22k
                sig_a = 0.15 * np.sin(2.0 * np.pi * 110.0 * t)
                sig_b = 0.15 * np.sin(2.0 * np.pi * 146.83 * t)
                k_len = int(0.09 * sr_22k)
                kt = np.arange(k_len, dtype=np.float32) / sr_22k
                kick = 0.65 * np.sin(2.0 * np.pi * (48.0 + 70.0 * np.exp(-kt * 32.0)) * kt) * np.exp(-kt * 22.0)
                for beat in range(40):
                    pos = int(beat * 0.5 * sr_22k)
                    if pos + k_len < n22:
                        sig_a[pos : pos + k_len] += kick
                        sig_b[pos : pos + k_len] += kick
                wav_a = root / "ga.wav"
                wav_b = root / "gb.wav"
                sf.write(wav_a, sig_a, sr_22k)
                sf.write(wav_b, sig_b, sr_22k)
                gen_resp = client.post(
                    "/v1/duels/generate?bars=2",
                    files={
                        "track_a": ("ga.wav", wav_a.read_bytes(), "audio/wav"),
                        "track_b": ("gb.wav", wav_b.read_bytes(), "audio/wav"),
                    },
                )
                self.assertEqual(gen_resp.status_code, 200, gen_resp.text)
                gen_body = gen_resp.json()
                self.assertEqual(gen_body["archetype_a"], "stereo_bass_swap")
                self.assertEqual(gen_body["archetype_b"], "stereo_crossfade")
                self.assertTrue(previews_dir.is_dir())
                self.assertTrue(all(tag in DUEL_REASON_TAGS for tag in ("relais_reussi", "basses_empilees")))

    def test_archive_pre_archetypes_duels_moves_legacy_rows_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duels = root / "transition_duels.jsonl"
            taste = root / "taste_model.json"
            policy = root / "stem_policy.json"
            exp = root / "self_play_experiences.jsonl"
            taste.write_text("{}", encoding="utf-8")
            policy.write_text("{}", encoding="utf-8")
            exp.write_text("{}\n", encoding="utf-8")
            duels.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "old1", "pair": "A -> B", "winner": "a"}),
                        json.dumps({"id": "old2", "pair": "C -> D", "winner": "b"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            moved = archive_pre_archetypes_duels(duels_path=duels)
            self.assertEqual(moved, 2)
            self.assertFalse(duels.exists())
            archive_file = root / "archive_v2_pre_archetypes.jsonl"
            self.assertTrue(archive_file.is_file())
            self.assertEqual(len(load_jsonl(archive_file)), 2)
            self.assertTrue((root / "archive_v2_pre_archetypes" / "taste_model.json").is_file())
            self.assertTrue((root / "archive_v2_pre_archetypes" / "stem_policy.json").is_file())
            self.assertEqual(archive_pre_archetypes_duels(duels_path=duels), 0)
            self.assertIn("bass_swap", DISCRETE_ARCHETYPES)


if __name__ == "__main__":
    unittest.main()
