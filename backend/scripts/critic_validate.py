"""Valide l'oreille interne sur de vrais morceaux : sait-elle détecter des défauts connus ?

    python -m scripts.critic_validate [--pairs 8] [--folder DOSSIER]

Pour chaque paire A->B on fabrique une transition propre puis des variantes
volontairement sabotées (décalage de beat, basses cumulées, trou, tempo non corrigé).
Métrique : part des paires où `propre` obtient un meilleur score que la variante
sabotée (1.0 = le critique ne se trompe jamais). Ce test ne mesure PAS le goût
musical : seulement la détection de défauts objectifs.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.config import settings
from app.critic import CriticProfile, TransitionCritic
from app.transition_lab import LAB_SR, LabError, PairWindows, mix_baseline, prepare_pair

VARIANTS: dict[str, Callable[[PairWindows], np.ndarray]] = {
    "propre": lambda pair: mix_baseline(pair),
    "decalage_demi_temps": lambda pair: mix_baseline(pair, b_offset_beats=0.5),
    "decalage_quart_temps": lambda pair: mix_baseline(pair, b_offset_beats=0.25),
    "basses_cumulees": lambda pair: mix_baseline(pair, bass_swap=False),
    "trou_de_2_temps": lambda pair: mix_baseline(pair, gap=True),
    "tempo_non_corrige": lambda pair: mix_baseline(pair, stretch=False),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads" / "Telegram Desktop")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    tracks = sorted(args.folder.glob("*.mp3"))
    if len(tracks) < 4:
        parser.error("Pas assez de morceaux dans le dossier.")
    random.Random(args.seed).shuffle(tracks)

    profile_path = settings.transition_model_path.with_name("critic_reference_profile.json")
    critics = {"prior": TransitionCritic()}
    if profile_path.is_file():
        critics["calibre"] = TransitionCritic(
            CriticProfile.from_json(json.loads(profile_path.read_text(encoding="utf-8")))
        )

    results: list[dict[str, object]] = []
    index = 0
    while len(results) < args.pairs and index + 1 < len(tracks):
        path_a, path_b = tracks[index], tracks[index + 1]
        index += 2
        try:
            pair = prepare_pair(path_a, path_b)
        except LabError as error:
            print(f"-- paire ignorée ({path_a.stem[:25]} -> {path_b.stem[:25]}): {error}")
            continue
        scores: dict[str, dict[str, float]] = {name: {} for name in critics}
        for variant, build in VARIANTS.items():
            mix = build(pair)
            for name, critic in critics.items():
                scores[name][variant] = critic.score(mix, LAB_SR).overall
        results.append(
            {"a": path_a.stem, "b": path_b.stem, "rate": round(pair.rate, 4), "scores": scores}
        )
        print(f"[{len(results)}/{args.pairs}] {path_a.stem[:28]} -> {path_b.stem[:28]} (rate {pair.rate:.3f})")

    for name in critics:
        print(f"\n== Profil « {name} » : P(propre > variante) sur {len(results)} paires ==")
        for variant in list(VARIANTS)[1:]:
            usable = [
                item for item in results
                if variant != "tempo_non_corrige" or abs(float(item["rate"]) - 1.0) > 0.015  # type: ignore[arg-type]
            ]
            if not usable:
                print(f"{variant:>22}: n/a (tempos déjà identiques)")
                continue
            wins = sum(
                1 for item in usable
                if item["scores"][name]["propre"] > item["scores"][name][variant]  # type: ignore[index]
            )
            gap = float(np.mean([
                item["scores"][name]["propre"] - item["scores"][name][variant]  # type: ignore[index]
                for item in usable
            ]))
            print(f"{variant:>22}: {wins}/{len(usable)} = {wins / len(usable):.2f}   écart moyen {gap:+.3f}")
        mean_clean = float(np.mean([item["scores"][name]["propre"] for item in results]))  # type: ignore[index]
        print(f"{'score moyen « propre »':>22}: {mean_clean:.3f}")

    out = settings.previews_dir.parent / "prototypes" / "critic_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDétail: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
