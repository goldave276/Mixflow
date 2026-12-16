"""Calibre l'oreille interne sur de vraies transitions humaines (vidéos de démonstration).

    python -m scripts.calibrate_critic [fichiers...]

Sans argument : `Downloads/WhatsApp Video*.mp4`. Écrit
`backend/data/models/critic_reference_profile.json` et affiche une validation
leave-one-out (chaque référence est notée par un profil calibré SANS elle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import settings
from app.critic import TransitionCritic, calibrate_profile, measure
from app.renderer import RenderError, decode_stereo
from app.transition_lab import LAB_SR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.transition_model_path.with_name("critic_reference_profile.json"),
    )
    args = parser.parse_args()
    paths = (
        [Path(value).expanduser() for value in args.inputs]
        if args.inputs
        else sorted((Path.home() / "Downloads").glob("WhatsApp Video*.mp4"))
    )
    paths = [path for path in paths if path.is_file()]
    if len(paths) < 3:
        parser.error("Au moins 3 références sont nécessaires pour une calibration.")

    names: list[str] = []
    raws: list[dict[str, float]] = []
    for path in paths:
        try:
            audio = decode_stereo(path, LAB_SR)
        except (RenderError, OSError, ValueError) as error:
            print(f"Ignorée: {path.name} ({error})")
            continue
        names.append(path.name)
        raws.append(measure(audio, LAB_SR))

    print("\n== Mesures brutes par référence ==")
    for name, raw in zip(names, raws, strict=True):
        compact = " ".join(f"{key}={value:.3f}" for key, value in raw.items())
        print(f"{name[-28:]:>28}  {compact}")

    print("\n== Validation leave-one-out (profil calibré sans la référence testée) ==")
    held_out: list[float] = []
    for index, name in enumerate(names):
        others = [raw for position, raw in enumerate(raws) if position != index]
        report = TransitionCritic(calibrate_profile(others)).score_raw(raws[index])
        held_out.append(report.overall)
        weakest = min(report.scores, key=lambda key: report.scores[key])
        print(f"{name[-28:]:>28}  overall={report.overall:.3f}  maillon faible={weakest} ({report.scores[weakest]:.2f})")
    print(f"moyenne LOO = {sum(held_out) / len(held_out):.3f}")

    profile = calibrate_profile(raws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nProfil écrit: {args.output} ({profile.references} références)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
