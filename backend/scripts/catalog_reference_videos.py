from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.audio import AudioDecodeError, analyze_audio_file
from app.config import settings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse localement les vidéos de démonstration de transitions."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="vidéos MP4 ; par défaut Downloads/WhatsApp Video*.mp4",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.transition_model_path.with_name(
            "transition_video_reference_catalog.json"
        ),
    )
    args = parser.parse_args()

    paths = (
        [Path(value).expanduser() for value in args.inputs]
        if args.inputs
        else sorted((Path.home() / "Downloads").glob("WhatsApp Video*.mp4"))
    )
    paths = [path for path in paths if path.is_file()]
    if not paths:
        parser.error("Aucune vidéo de référence trouvée.")

    references: list[dict[str, Any]] = []
    for path in paths:
        try:
            result = analyze_audio_file(
                path,
                settings.sample_rate,
                embedding_model=None,
                include_embedding=False,
            )
        except (AudioDecodeError, OSError, ValueError) as error:
            print(f"Ignorée: {path.name} ({error})")
            continue
        acoustic = result["acoustic"]
        references.append(
            {
                "filename": path.name,
                "source_path": str(path.resolve()),
                "role": "transition_reference",
                "label": "user_demonstration",
                "annotation_status": "needs_technique_label",
                "duration_sec": acoustic.duration_sec,
                "acoustic": acoustic.model_dump(mode="json"),
                "segments": [segment.model_dump(mode="json") for segment in result["segments"]],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(references, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "videos": len(references),
                "catalog": str(args.output.resolve()),
                "status": "audio_reference_catalogued",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
