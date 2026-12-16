"""Génère deux bancs de duels strictement disjoints (20 calibration + 30 validation).

    python -m scripts.split_duel_banks --library-dir D:\\music [--metadata tracks.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import settings
from app.duel_banks import split_disjoint_banks

AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"})


def _scan_audio_tracks(library_dir: Path) -> list[dict[str, str | None]]:
    tracks: list[dict[str, str | None]] = []
    for path in sorted(library_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        stem = path.stem
        artist = stem.split(" - ", 1)[0].strip() if " - " in stem else stem
        rel_parent = path.parent.relative_to(library_dir)
        genre = rel_parent.parts[0] if rel_parent.parts else None
        tracks.append(
            {
                "track_id": str(path.resolve()),
                "path": str(path.resolve()),
                "title": stem,
                "artist": artist,
                "genre": genre,
            }
        )
    return tracks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None, help="JSON ou JSONL décrivant pistes ou paires")
    parser.add_argument("--calibration-size", type=int, default=20)
    parser.add_argument("--validation-size", type=int, default=30)
    parser.add_argument("--seed", type=str, default="mixflow-m2")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.transition_model_path.with_name("duel_banks_split.json"),
    )
    args = parser.parse_args()

    items: list[object] = []
    if args.metadata is not None:
        raw_text = args.metadata.read_text(encoding="utf-8")
        if args.metadata.suffix.lower() == ".jsonl":
            items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            loaded = json.loads(raw_text)
            if not isinstance(loaded, list):
                raise ValueError("Le fichier JSON de métadonnées doit contenir une liste.")
            items = loaded
    elif args.library_dir is not None:
        items = list(_scan_audio_tracks(args.library_dir))
    else:
        parser.error("Spécifiez --library-dir ou --metadata.")

    split = split_disjoint_banks(
        items,
        calibration_size=args.calibration_size,
        validation_size=args.validation_size,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Bancs écrits : {args.output} "
        f"(cal={len(split.calibration_pairs)}, val={len(split.validation_pairs)}, "
        f"communs={split.metadata['shared_tracks_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
