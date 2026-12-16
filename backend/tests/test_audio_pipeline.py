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
from app import self_play as self_play_mod
from app.audio import analyze_audio_file, decode_audio_file
from app.dataset import TransitionFeedbackStore
from app.learning import PairPreferenceModel
from app.main import app
from app.schemas import PairPreferenceExample, TransitionPlanPayload
from app.transition_learning import TransitionPreferenceModel


class AudioPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._backend_tmp = tempfile.TemporaryDirectory()
        root = Path(self._backend_tmp.name)
        self._backend_model_path = root / "model.json"
        self._original_feedback_store = main_app.feedback_store
        self._original_transition_model = main_app.transition_preference_model
        main_app.feedback_store = TransitionFeedbackStore(root / "feedback.jsonl")
        main_app.transition_preference_model = TransitionPreferenceModel(self._backend_model_path)

    def tearDown(self) -> None:
        main_app.feedback_store = self._original_feedback_store
        main_app.transition_preference_model = self._original_transition_model
        self._backend_tmp.cleanup()

    def test_feedback_store_merges_by_transition_id_and_survives_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            store = TransitionFeedbackStore(path)
            first = {
                "id": "transition-1",
                "rating": "bad",
                "features": {"fromBpm": 120},
                "decision": {"strategy": "crossfade"},
            }
            replacement = {**first, "rating": "good"}
            merged = store.merge([first, {
                "id": "transition-2",
                "rating": "good",
                "features": {"fromBpm": 121},
                "decision": {"strategy": "echo_out"},
            }])
            self.assertEqual(len(merged), 2)
            self.assertEqual(store.merge([replacement])[-2]["rating"], "good")
            restored = TransitionFeedbackStore(path)
            records = restored.load()

        self.assertEqual(len(records), 2)
        self.assertEqual(
            next(record for record in records if record["id"] == "transition-1")["rating"],
            "good",
        )

    def test_feedback_store_rejects_an_unknown_dataset_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = TransitionFeedbackStore(Path(directory) / "feedback.jsonl")
            with self.assertRaisesRegex(ValueError, "Version de dataset"):
                store.merge([{
                    "schema": "mixflow.transition-feedback.v99",
                    "id": "invalid",
                    "rating": "bad",
                    "features": {},
                    "decision": {},
                }])
            self.assertEqual(store.load(), [])

    def test_feedback_store_and_model_accept_dj_ratings(self) -> None:
        records = [
            {
                "id": "signature-1",
                "rating": "signature",
                "assessment": {"quality": 1, "innovation": 1},
                "features": {"fromBpm": 120},
                "decision": {"strategy": "crossfade"},
            },
            {
                "id": "avoid-1",
                "rating": "avoid",
                "assessment": {"quality": 0.05, "innovation": 0.05},
                "features": {"fromBpm": 128},
                "decision": {"strategy": "echo_out"},
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            store = TransitionFeedbackStore(Path(directory) / "feedback.jsonl")
            merged = store.merge(records)
            model = TransitionPreferenceModel(Path(directory) / "model.json")
            good_count, bad_count, mode = model.fit(merged)

        self.assertEqual((good_count, bad_count, mode), (1, 1, "preference"))
        self.assertEqual(model.good_records, 1)
        self.assertEqual(model.bad_records, 1)
        innovation = model.predict_innovation(
            {"fromBpm": 120},
            {"strategy": "crossfade"},
        )
        self.assertIsNotNone(innovation)
        self.assertGreaterEqual(float(innovation), 0.0)
        self.assertLessEqual(float(innovation), 1.0)

    def test_fastapi_health_and_preference_endpoints(self) -> None:
        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["service"], "ok")
        initial_feedback_status = client.get("/v1/feedback/status")
        self.assertEqual(initial_feedback_status.json()["status"], "not_ready")
        self.assertFalse(initial_feedback_status.json()["published"])

        train = client.post(
            "/v1/preferences/train",
            json={
                "examples": [
                    {"left_embedding": [1, 0], "right_embedding": [1, 0], "label": "good"},
                    {"left_embedding": [0.9, 0.1], "right_embedding": [1, 0], "label": "good"},
                    {"left_embedding": [-1, 0], "right_embedding": [1, 0], "label": "bad"},
                    {"left_embedding": [-0.8, 0.2], "right_embedding": [1, 0], "label": "bad"},
                ]
            },
        )
        self.assertEqual(train.status_code, 200)
        prediction = client.post(
            "/v1/preferences/predict",
            json={"left_embedding": [1, 0], "right_embedding": [1, 0]},
        )
        self.assertEqual(prediction.status_code, 200)
        self.assertGreater(prediction.json()["good_probability"], prediction.json()["bad_probability"])

        feedback_records = [
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": "good-1",
                "rating": "good",
                "features": {"fromBpm": 110, "toBpm": 112, "camelotCompat": 1},
                "decision": {"strategy": "echo_out", "bars": 16, "durationSec": 32},
            },
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": "good-2",
                "rating": "good",
                "features": {"fromBpm": 111, "toBpm": 113, "camelotCompat": 1},
                "decision": {"strategy": "echo_out", "bars": 16, "durationSec": 32},
            },
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": "bad-1",
                "rating": "bad",
                "features": {"fromBpm": 150, "toBpm": 90, "camelotCompat": 0},
                "decision": {"strategy": "crossfade", "bars": 4, "durationSec": 8},
            },
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": "bad-2",
                "rating": "bad",
                "features": {"fromBpm": 145, "toBpm": 88, "camelotCompat": 0},
                "decision": {"strategy": "crossfade", "bars": 4, "durationSec": 8},
            },
        ]
        feedback_records.extend(
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": f"good-{index}",
                "rating": "good",
                "features": {"fromBpm": 110 + index % 3, "toBpm": 112, "camelotCompat": 1},
                "decision": {"strategy": "echo_out" if index % 2 == 0 else "filter_sweep", "bars": 16, "durationSec": 32},
            }
            for index in range(3, 121)
        )
        feedback_records.extend(
            {
                "schema": "mixflow.transition-feedback.v1",
                "id": f"bad-{index}",
                "rating": "bad",
                "features": {"fromBpm": 150 + index % 3, "toBpm": 90, "camelotCompat": 0},
                "decision": {"strategy": "crossfade", "bars": 4, "durationSec": 8},
            }
            for index in range(3, 31)
        )
        feedback_train = client.post("/v1/feedback/train", json={"records": feedback_records})
        self.assertEqual(feedback_train.status_code, 200)
        self.assertEqual(feedback_train.json()["mode"], "preference")
        self.assertEqual(feedback_train.json()["submitted_records"], 150)
        self.assertEqual(feedback_train.json()["records"], 150)
        self.assertEqual(feedback_train.json()["good_records"], 120)
        self.assertEqual(feedback_train.json()["bad_records"], 30)
        self.assertEqual(feedback_train.json()["dataset_records"], 150)
        self.assertEqual(feedback_train.json()["strategy_count"], 3)
        self.assertIsNotNone(feedback_train.json()["cv_roc_auc"])
        self.assertIsNotNone(feedback_train.json()["cv_f1_bad"])
        self.assertEqual(feedback_train.json()["evaluation_folds"], 5)
        self.assertTrue(feedback_train.json()["model_id"].startswith("transition-feedback-"))
        self.assertEqual(
            feedback_train.json()["model_version"], "mixflow.transition-model.v1"
        )
        feedback_status = client.get("/v1/feedback/status")
        self.assertEqual(feedback_status.status_code, 200)
        self.assertEqual(feedback_status.json()["status"], "ready")
        self.assertTrue(feedback_status.json()["published"])
        self.assertEqual(feedback_status.json()["strategy_count"], 3)
        self.assertEqual(feedback_status.json()["records"], 150)
        self.assertEqual(
            feedback_status.json()["model_id"], feedback_train.json()["model_id"]
        )
        restored = TransitionPreferenceModel(self._backend_model_path)
        self.assertTrue(restored.published)
        self.assertEqual(restored.artifact_id, feedback_train.json()["model_id"])
        self.assertEqual(restored.strategy_count, 3)
        self.assertIsNotNone(restored.cv_roc_auc)
        self.assertIsNotNone(restored.cv_f1_bad)
        self.assertEqual(restored.evaluation_folds, 5)
        feedback_prediction = client.post(
            "/v1/feedback/predict",
            json={"features": feedback_records[0]["features"], "decision": feedback_records[0]["decision"]},
        )
        self.assertEqual(feedback_prediction.status_code, 200)
        self.assertTrue(feedback_prediction.json()["ready"])
        self.assertGreater(
            feedback_prediction.json()["good_probability"],
            feedback_prediction.json()["bad_probability"],
        )
        self.assertIsNotNone(feedback_prediction.json()["innovation_score"])

    def test_transition_model_learns_what_to_avoid_with_bad_feedback_only(self) -> None:
        records = [
            {
                "rating": "bad",
                "features": {"fromBpm": 110 + index, "toBpm": 112, "camelotCompat": 0.2},
                "decision": {"strategy": "reverb_tail", "bars": 4, "durationSec": 8},
            }
            for index in range(4)
        ]
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.json"
            model = TransitionPreferenceModel(model_path)
            good, bad, mode = model.fit(records)
            predicted_good, predicted_bad = model.predict(
                records[0]["features"], records[0]["decision"]
            )
            restored = TransitionPreferenceModel(model_path)
            restored_good, restored_bad = restored.predict(
                records[0]["features"], records[0]["decision"]
            )

        self.assertEqual((good, bad, mode), (0, 4, "avoidance"))
        self.assertLess(predicted_good, predicted_bad)
        self.assertTrue(restored.ready)
        self.assertFalse(restored.published)
        self.assertIsNone(restored.cv_roc_auc)
        self.assertEqual(restored.mode, "avoidance")
        self.assertEqual((restored.records, restored.good_records, restored.bad_records), (4, 0, 4))
        self.assertAlmostEqual(restored_good, predicted_good)
        self.assertAlmostEqual(restored_bad, predicted_bad)

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_decodes_waveform_and_extracts_learned_model_input_features(self) -> None:
        sample_rate = 48_000
        time = np.arange(sample_rate * 3, dtype=np.float32) / sample_rate
        signal = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.wav"
            sf.write(path, signal, sample_rate)

            decoded = decode_audio_file(path, sample_rate)
            result = analyze_audio_file(
                path,
                sample_rate,
                embedding_model=None,
                include_embedding=False,
            )

        self.assertGreater(decoded.size, sample_rate * 2)
        self.assertAlmostEqual(result["acoustic"].duration_sec, 3.0, places=2)
        self.assertGreater(result["acoustic"].spectral_centroid_hz, 0)
        self.assertIsNone(result["embedding"])
        self.assertGreaterEqual(len(result["segments"]), 1)

    def test_preference_model_learns_from_good_and_bad_audio_pairs(self) -> None:
        examples = [
            PairPreferenceExample(left_embedding=[1, 0], right_embedding=[1, 0], label="good"),
            PairPreferenceExample(left_embedding=[0.9, 0.1], right_embedding=[1, 0], label="good"),
            PairPreferenceExample(left_embedding=[-1, 0], right_embedding=[1, 0], label="bad"),
            PairPreferenceExample(left_embedding=[-0.8, 0.2], right_embedding=[1, 0], label="bad"),
        ]
        model = PairPreferenceModel()
        model.fit(examples)

        good, bad = model.predict([1, 0], [1, 0])
        self.assertGreater(good, bad)

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_render_preview_endpoint_returns_a_streamable_automix_file(self) -> None:
        sample_rate = 44_100
        time = np.arange(sample_rate * 8, dtype=np.float32) / sample_rate
        left = 0.25 * np.sin(2 * np.pi * 110 * time)
        right = 0.2 * np.sin(2 * np.pi * 220 * time)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track_a = root / "a.wav"
            track_b = root / "b.wav"
            sf.write(track_a, left, sample_rate)
            sf.write(track_b, right, sample_rate)
            client = TestClient(app)
            response = client.post(
                "/v1/render-preview?bars=2&preference_good_probability=0.83",
                files={
                    "track_a": ("a.wav", track_a.read_bytes(), "audio/wav"),
                    "track_b": ("b.wav", track_b.read_bytes(), "audio/wav"),
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["bars"], 2)
        self.assertIn("loopSrc=", payload["selected_profile"])
        self.assertIn("learnedPreference=0.83", payload["selected_profile"])
        self.assertEqual(payload["transition_plan"]["schema"], "mixflow.transition-plan.v1")
        self.assertEqual(payload["transition_plan"]["from_deck"], "A")
        self.assertGreater(len(payload["transition_plan"]["actions"]), 10)
        preview = client.get(payload["preview_url"])
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.headers["content-type"], "audio/wav")
        Path(payload["output_path"]).unlink(missing_ok=True)

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_render_preview_endpoint_renders_the_canonical_src_plan(self) -> None:
        sample_rate = 44_100
        time = np.arange(sample_rate * 8, dtype=np.float32) / sample_rate
        left = 0.25 * np.sin(2 * np.pi * 110 * time)
        right = 0.2 * np.sin(2 * np.pi * 220 * time)
        plan = {
            "schema": "mixflow.transition-plan.v1",
            "from_deck": "A",
            "to_deck": "B",
            "strategy": "crossfade",
            "bars": 2,
            "duration_sec": 2.0,
            "outgoing_start_sec": 4.0,
            "incoming_start_sec": 0.0,
            "target_playback_rate": 1.0,
            "echo_delay_sec": 0.25,
            "confidence": 0.88,
            "vocal_collision_probability": 0.05,
            "reason": "plan local canonique",
            "actions": [
                {"type": "set-gain", "deck": "A", "value": 1.0, "atSec": 4.0},
                {"type": "set-gain", "deck": "B", "value": 0.0, "atSec": 4.0},
                {"type": "set-gain", "deck": "A", "value": 0.0, "atSec": 6.0},
                {"type": "set-gain", "deck": "B", "value": 1.0, "atSec": 6.0},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track_a = root / "a.wav"
            track_b = root / "b.wav"
            sf.write(track_a, left, sample_rate)
            sf.write(track_b, right, sample_rate)
            client = TestClient(app)
            response = client.post(
                "/v1/render-preview",
                data={"transition_plan": json.dumps(plan)},
                files={
                    "track_a": ("a.wav", track_a.read_bytes(), "audio/wav"),
                    "track_b": ("b.wav", track_b.read_bytes(), "audio/wav"),
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["plan_applied"])
        self.assertEqual(payload["candidates_evaluated"], 1)
        self.assertIn("plan=v1", payload["selected_profile"])
        Path(payload["output_path"]).unlink(missing_ok=True)

    def test_prune_old_previews_caps_wav_count_and_train_local_accepts_v2_ratings(self) -> None:
        from scripts.train_local_dataset import load_unique_records

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for idx in range(5):
                wav = root / f"preview_{idx}.wav"
                wav.write_bytes(b"RIFF")
            main_app._prune_old_previews(root, max_files=2)
            self.assertEqual(len(list(root.glob("*.wav"))), 2)

            jsonl = root / "mixflow-ai-dataset-test.jsonl"
            jsonl.write_text(
                "\n".join([
                    json.dumps({"id": "r1", "rating": "signature", "features": {"fromBpm": 120}, "decision": {"strategy": "eq_transition"}}),
                    json.dumps({"id": "r2", "rating": "avoid", "features": {"fromBpm": 122}, "decision": {"strategy": "backspin_cut"}}),
                ]),
                encoding="utf-8",
            )
            records = load_unique_records([jsonl])
        self.assertEqual(len(records), 2)
        self.assertEqual({r["rating"] for r in records}, {"signature", "avoid"})

    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
    def test_render_preview_opus_encoding_serves_webm_when_ffmpeg_supports_it(self) -> None:
        sample_rate = 44_100
        time = np.arange(sample_rate * 8, dtype=np.float32) / sample_rate
        left = 0.25 * np.sin(2 * np.pi * 110 * time)
        right = 0.2 * np.sin(2 * np.pi * 220 * time)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track_a = root / "a.wav"
            track_b = root / "b.wav"
            sf.write(track_a, left, sample_rate)
            sf.write(track_b, right, sample_rate)
            client = TestClient(app)
            response = client.post(
                "/v1/render-preview?bars=2&output_format=opus",
                files={
                    "track_a": ("a.wav", track_a.read_bytes(), "audio/wav"),
                    "track_b": ("b.wav", track_b.read_bytes(), "audio/wav"),
                },
            )
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            out_path = Path(payload["output_path"])
            self.assertTrue(out_path.is_file())
            served = client.get(payload["preview_url"])
            self.assertEqual(served.status_code, 200)
            if out_path.suffix == ".webm":
                self.assertTrue(served.headers["content-type"].startswith("audio/webm"))
            else:
                self.assertTrue(served.headers["content-type"].startswith("audio/wav"))
            out_path.unlink(missing_ok=True)

    def test_duel_vote_forwards_archetypes_and_reason_tags_over_http(self) -> None:
        root = Path(self._backend_tmp.name)
        duels_path = root / "duels.jsonl"
        taste_path = root / "taste.json"
        for strategy in ("sub_swap_sculpt", "beatmatch_blend", "instant_cut", "echo_out", "loop_transition"):
            plan = TransitionPlanPayload(
                schema="mixflow.transition-plan.v1",
                from_deck="A",
                to_deck="B",
                strategy=strategy,
                bars=8,
                duration_sec=16.0,
                outgoing_start_sec=60.0,
                incoming_start_sec=8.0,
                target_playback_rate=1.0,
                echo_delay_sec=0.25,
                confidence=0.85,
                vocal_collision_probability=0.01,
                reason="test",
            )
            self.assertEqual(plan.strategy, strategy)

        valid_21d = [0.02, 0.9, 0.9, 0.9, 1.0, 0.9, 0.5, 2.0, 0.5, 2.0, 0.6, 0.5, 0.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        with (
            patch.object(main_app, "PENDING_DUELS_PATH", root / "pending_duels.json"),
            patch.dict(main_app.PENDING_DUEL_EXPERIENCES, {}, clear=True),
            patch.dict(main_app.PENDING_DUEL_ALIASES, {}, clear=True),
            patch.object(
                main_app,
                "record_duel",
                lambda pair, fa, fb, w, **kw: self_play_mod.record_duel(
                    pair, fa, fb, w, duels_path=duels_path, model_path=taste_path, **kw
                ),
            ),
        ):
            client = TestClient(app)
            resp = client.post(
                "/v1/duels/vote",
                json={
                    "pair": "A -> B",
                    "features_a": valid_21d,
                    "features_b": valid_21d,
                    "winner": "a",
                    "archetype_a": "bass_swap",
                    "archetype_b": "filter_echo_out",
                    "reason_tags": ["relais_reussi", "juste_un_crossfade"],
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            rows = self_play_mod.load_jsonl(duels_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["archetype_a"], "bass_swap")
            self.assertEqual(rows[0]["archetype_b"], "filter_echo_out")
            self.assertEqual(rows[0]["reason_tags"], ["relais_reussi", "juste_un_crossfade"])


if __name__ == "__main__":
    unittest.main()
