import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio import analyze_audio_file, decode_audio_file
from app.learning import PairPreferenceModel
from app.main import app
from app.schemas import PairPreferenceExample
from app.transition_learning import TransitionPreferenceModel


class AudioPipelineTests(unittest.TestCase):
    def test_fastapi_health_and_preference_endpoints(self) -> None:
        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["service"], "ok")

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
        feedback_train = client.post("/v1/feedback/train", json={"records": feedback_records})
        self.assertEqual(feedback_train.status_code, 200)
        self.assertEqual(feedback_train.json()["mode"], "preference")
        self.assertEqual(feedback_train.json()["good_records"], 2)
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
            model = TransitionPreferenceModel(Path(directory) / "model.json")
            good, bad, mode = model.fit(records)
            predicted_good, predicted_bad = model.predict(
                records[0]["features"], records[0]["decision"]
            )

        self.assertEqual((good, bad, mode), (0, 4, "avoidance"))
        self.assertLess(predicted_good, predicted_bad)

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
        preview = client.get(payload["preview_url"])
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.headers["content-type"], "audio/wav")
        Path(payload["output_path"]).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
