from __future__ import annotations

import unittest

from app.duel_banks import split_disjoint_banks


def _synthetic_library() -> list[dict[str, str]]:
    genres = ("Afrobeats", "Afrobeats", "Amapiano", "Hip-Hop", "House", "Dancehall")
    tracks: list[dict[str, str]] = []
    for idx in range(36):
        tracks.append(
            {
                "track_id": f"trk-{idx:03d}",
                "path": f"/music/trk-{idx:03d}.wav",
                "artist": f"Artist-{idx:02d}",
                "genre": genres[idx % len(genres)],
                "title": f"Song {idx}",
            }
        )
    return tracks


class DuelBanksTests(unittest.TestCase):
    def test_split_disjoint_banks_zero_shared_tracks_and_strict_caps(self) -> None:
        tracks = _synthetic_library()
        split_a = split_disjoint_banks(tracks, calibration_size=20, validation_size=30)
        split_b = split_disjoint_banks(tracks, calibration_size=20, validation_size=30)
        self.assertEqual(split_a, split_b)

        cal_set = set(split_a.calibration_tracks)
        val_set = set(split_a.validation_tracks)
        self.assertEqual(cal_set & val_set, set())
        self.assertEqual(len(split_a.calibration_pairs), 20)
        self.assertEqual(len(split_a.validation_pairs), 30)
        self.assertEqual(split_a.metadata["shared_tracks_count"], 0)

        for pairs, size in ((split_a.calibration_pairs, 20), (split_a.validation_pairs, 30)):
            pair_counts: dict[tuple[str, str], int] = {}
            artist_counts: dict[str, int] = {}
            non_afro_genres: set[str] = set()
            for a, b in pairs:
                id_a = str(a["track_id"])
                id_b = str(b["track_id"])
                self.assertNotEqual(id_a, id_b)
                pk = (id_a, id_b) if id_a <= id_b else (id_b, id_a)
                pair_counts[pk] = pair_counts.get(pk, 0) + 1
                art_a = str(a["artist"])
                art_b = str(b["artist"])
                artist_counts[art_a] = artist_counts.get(art_a, 0) + 1
                if art_b != art_a:
                    artist_counts[art_b] = artist_counts.get(art_b, 0) + 1
                for g in (a.get("genre"), b.get("genre")):
                    if g and g not in ("afrobeat", "afrobeats", "amapiano"):
                        non_afro_genres.add(str(g))
            self.assertLessEqual(max(pair_counts.values()) / size, 0.20 + 1e-9)
            self.assertLessEqual(max(artist_counts.values()) / size, 0.20 + 1e-9)
            self.assertGreaterEqual(len(non_afro_genres), 2)

    def test_split_disjoint_banks_rejects_missing_genre_diversity_or_artist_cap(self) -> None:
        only_afro = [
            {"track_id": f"af-{i}", "artist": f"Artist-{i}", "genre": "Afrobeats" if i % 2 == 0 else "Amapiano"}
            for i in range(30)
        ]
        with self.assertRaises(ValueError):
            split_disjoint_banks(only_afro, calibration_size=10, validation_size=10)

        monopoly_artist = [
            {"track_id": f"m-{i}", "artist": "SingleStar", "genre": ("House", "Dancehall", "Hip-Hop")[i % 3]}
            for i in range(24)
        ]
        with self.assertRaises(ValueError):
            split_disjoint_banks(monopoly_artist, calibration_size=10, validation_size=10)


if __name__ == "__main__":
    unittest.main()
