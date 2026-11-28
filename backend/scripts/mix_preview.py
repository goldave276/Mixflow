from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.renderer import RenderError, render_preview


def main() -> int:
    parser = argparse.ArgumentParser(description="Produit un preview.wav audible A → B")
    parser.add_argument("track_a", type=Path, help="morceau sortant A")
    parser.add_argument("track_b", type=Path, help="morceau entrant B")
    parser.add_argument("-o", "--output", type=Path, default=Path("backend/data/previews/preview.wav"))
    parser.add_argument("--bars", type=int, default=16)
    parser.add_argument("--max-stretch", type=float, default=0.08)
    args = parser.parse_args()

    try:
        report = render_preview(
            args.track_a,
            args.track_b,
            args.output,
            bars=args.bars,
            max_stretch=args.max_stretch,
        )
    except (OSError, RenderError) as error:
        parser.error(str(error))
    print(json.dumps(report.__dict__, indent=2, ensure_ascii=False))
    print(f"\nÉcoute le fichier : {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
