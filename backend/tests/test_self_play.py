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
    extract_pair_features,
    record_duel,
    record_experience,
    search_best_transition,
)
from app.stem_mix import StemAction, action_signature
from app.stems import STEM_NAMES
from app.transition_lab import PairWindows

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
        self.assertGreaterEqual(raw.drums_swap_width, 1.0)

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

    def test_bradley_terry_score_stays_calibrated_on_constant_features(self) -> None:
        duels = [
            {
                "features_a": [0.02, 0.99, 1.0, 0.9, 1.0, 0.95, 0.5, 1.0, 0.5, 0.25, 0.5, 0.5, 0.5, 1.5, 0.85, 0.7, 0.0],
                "features_b": [0.02, 0.988, 1.0, 0.8, 1.0, 0.94, 0.5, 4.0, 0.5, 2.0, 0.6, 0.6, 0.4, 4.0, 0.0, 0.0, 0.0],
                "winner": "a",
            }
            for _ in range(4)
        ]
        model = BradleyTerryTasteModel()
        self.assertTrue(model.fit(duels))
        assert model.scale is not None
        self.assertGreaterEqual(float(model.scale.min()), 0.05)
        score_win = model.score(duels[0]["features_a"])
        score_lose = model.score(duels[0]["features_b"])
        self.assertGreater(score_win, score_lose)
        self.assertGreater(score_win, 0.55)
        self.assertLess(score_win, 0.99)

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

    def test_policy_fx_head_is_not_diluted_by_legacy_8d_experiences(self) -> None:
        base_features = [1.0, 0.0, 0.2, 0.2, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2]
        legacy_action = [0.5, 4.0, 0.5, 2.0, 0.625, 0.625, 0.375, 4.0]
        fx_action = [*legacy_action, 0.8, 0.7, 4.0]
        experiences = [
            {
                "pair_features": [v + i * 0.002 for v in base_features],
                "action": legacy_action,
                "score": 0.9,
            }
            for i in range(40)
        ] + [
            {
                "pair_features": [v + i * 0.01 for v in base_features],
                "action": fx_action,
                "score": 0.9,
            }
            for i in range(6)
        ]
        pol = StemPolicyModel()
        self.assertTrue(pol.fit(experiences))
        pred = pol.predict(base_features)
        self.assertGreater(pred.filter_sweep, 0.6)
        self.assertGreater(pred.vocal_echo, 0.5)
        self.assertGreater(pred.loop_out_beats, 3.0)

    def test_search_never_repeats_signature_a_third_time(self) -> None:
        pair = _pair()
        stems_a, stems_b = _stems(pair)
        critic = TransitionCritic()
        first_best, _ = search_best_transition(
            pair, stems_a, stems_b, critic, n_candidates=10, seed=7, originality=0.8
        )
        banned_sig = action_signature(first_best.action)
        innovative_best, _ = search_best_transition(
            pair,
            stems_a,
            stems_b,
            critic,
            n_candidates=10,
            seed=7,
            originality=0.8,
            recent_signatures=[banned_sig, banned_sig],
        )
        self.assertNotEqual(action_signature(innovative_best.action), banned_sig)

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
                self.assertEqual(len(payload["features_a"]), 17)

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


if __name__ == "__main__":
    unittest.main()
