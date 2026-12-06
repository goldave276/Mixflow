import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import online_library


class OnlineLibraryTests(unittest.TestCase):
    def test_search_audius_returns_valid_tracks(self) -> None:
        fake_discovery = {"data": ["https://dn1.audius.co"]}
        fake_search = {
            "data": [
                {
                    "id": "track_42",
                    "title": "Lagos Grooves",
                    "duration": 185,
                    "genre": "Afrobeats",
                    "permalink": "/dj/lagos-grooves",
                    "user": {"name": "DJ Lagos"},
                    "artwork": {"480x480": "https://img.audius.co/cover.jpg"},
                },
                {
                    "id": "bad/../../id",
                    "title": "Invalid ID",
                    "duration": 120,
                    "user": {"name": "X"},
                },
            ]
        }

        def fake_get_json(url: str, timeout: float = 8.0):
            if url == "https://api.audius.co":
                return fake_discovery
            if "/v1/tracks/search" in url:
                return fake_search
            raise AssertionError(f"Unexpected URL: {url}")

        with patch.object(online_library, "_http_get_json", side_effect=fake_get_json):
            items = online_library.search_online_tracks("afrobeats", provider="audius", limit=10)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].provider, "audius")
        self.assertEqual(items[0].track_id, "track_42")
        self.assertEqual(items[0].artist, "DJ Lagos")
        self.assertIn("/v1/tracks/track_42/stream", items[0].stream_url)

    def test_fetch_online_audio_rejects_path_traversal_and_logs_provenance(self) -> None:
        with self.assertRaises(online_library.OnlineLibraryError):
            online_library.fetch_online_audio("audius", "../secret")

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "online_sources.jsonl"
            with (
                patch.object(online_library, "_resolve_audius_host", return_value="https://dn1.audius.co"),
                patch.object(online_library, "_http_get_bytes", return_value=(b"MP3BYTES", "audio/mpeg")),
            ):
                data, mime, license_label = online_library.fetch_online_audio(
                    "audius",
                    "track_42",
                    provenance_log=log_path,
                )

            self.assertEqual(data, b"MP3BYTES")
            self.assertEqual(mime, "audio/mpeg")
            self.assertIn("Audius", license_label)
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["track_id"], "track_42")


if __name__ == "__main__":
    unittest.main()
