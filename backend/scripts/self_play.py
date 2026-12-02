"""Boucle d'auto-entraînement offline (Expert Iteration) sur la bibliothèque locale.

    python -m scripts.self_play [--pairs 4] [--candidates 16] [--folder DOSSIER]

Pour chaque paire compatible A -> B :
  1. Prépare les fenêtres alignées et sépare les stems (mis en cache).
  2. La Policy prédit un point de départ, puis l'explorateur teste N variantes.
  3. L'Oreille interne (Critique + anti-collision vocale + modèle de goût) classe les essais.
  4. Le meilleur essai est mémorisé et la Policy est réentraînée immédiatement.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from app.config import settings
from app.critic import CriticProfile, TransitionCritic
from app.self_play import (
    EXPERIENCES_PATH,
    BradleyTerryTasteModel,
    StemPolicyModel,
    evaluate_candidate,
    extract_pair_features,
    load_jsonl,
    record_experience,
    search_best_transition,
)
from app.stem_mix import StemAction
from app.stems import STEM_NAMES, StemUnavailable, separate_window
from app.transition_lab import LabError, prepare_pair


def _load_critic() -> TransitionCritic:
    profile = settings.transition_model_path.with_name("critic_reference_profile.json")
    if profile.is_file():
        return TransitionCritic(CriticProfile.from_json(json.loads(profile.read_text(encoding="utf-8"))))
    return TransitionCritic()


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}


def _collect_tracks(folders: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for folder in folders:
        if not folder.is_dir():
            continue
        for item in sorted(folder.rglob("*")):
            if item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS and "Copie" not in item.name:
                resolved = item.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(item)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--folder",
        type=Path,
        action="append",
        help="Dossier(s) audio à explorer (cumulable)",
    )
    args = parser.parse_args()

    folders = args.folder or [
        Path.home() / "Downloads" / "Telegram Desktop",
        Path.home() / "Music",
    ]
    tracks = _collect_tracks(folders)
    if len(tracks) < 2:
        parser.error("Pas assez de morceaux audio dans les dossiers.")

    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    all_pairs = [(a, b) for i, a in enumerate(tracks) for j, b in enumerate(tracks) if i != j]
    rng.shuffle(all_pairs)

    known_labels = {str(row.get("pair", "")) for row in load_jsonl(EXPERIENCES_PATH)}

    critic = _load_critic()
    taste = BradleyTerryTasteModel.load()
    policy = StemPolicyModel.load()
    print(
        f"Bibliothèque : {len(tracks)} titres ({len(all_pairs)} paires possibles, "
        f"{len(known_labels)} déjà apprises) | Policy={'prête' if policy.ready else 'prior'} "
        f"({policy.experience_count} exp.), Goût={'prêt' if taste.ready else 'neutre'} "
        f"({taste.duel_count} duels)"
    )

    processed = 0
    for path_a, path_b in all_pairs:
        if processed >= args.pairs:
            break
        label = f"{path_a.stem} -> {path_b.stem}"
        if label in known_labels:
            continue
        try:
            pair = prepare_pair(path_a, path_b, bars=args.bars)
        except LabError:
            continue

        t0 = time.perf_counter()
        try:
            raw_a = separate_window(pair.a_raw, pair.sr)
            raw_b = separate_window(pair.b_raw, pair.sr)
        except StemUnavailable as error:
            print(f"Arrêt : {error}")
            return 2

        stems_a: dict[str, object] = {}
        stems_b: dict[str, object] = {}
        for name in STEM_NAMES:
            stems_a[name], stems_b[name] = pair.place(raw_a[name], pair.stretch_b(raw_b[name]))

        pair_features = extract_pair_features(pair, stems_a, stems_b)  # type: ignore[arg-type]
        baseline = evaluate_candidate(
            pair, stems_a, stems_b, StemAction(), critic, taste  # type: ignore[arg-type]
        )
        policy_eval = (
            evaluate_candidate(
                pair, stems_a, stems_b, policy.predict(pair_features), critic, taste  # type: ignore[arg-type]
            )
            if policy.ready
            else None
        )
        best, _ = search_best_transition(
            pair,
            stems_a,  # type: ignore[arg-type]
            stems_b,  # type: ignore[arg-type]
            critic,
            policy=policy,
            taste_model=taste,
            n_candidates=args.candidates,
            seed=seed + processed,
        )
        policy = record_experience(label, pair_features, best)
        known_labels.add(label)
        processed += 1
        dt = time.perf_counter() - t0
        pol_txt = f" | pol={policy_eval.total_score:.3f}" if policy_eval is not None else ""
        print(
            f"[{processed}/{args.pairs}] {path_a.stem[:24]} -> {path_b.stem[:24]} "
            f"| prior={baseline.total_score:.3f}{pol_txt} -> best={best.total_score:.3f} "
            f"(voc={best.plan.vocal_overlap:.3f}, crit={best.report.overall:.3f}) [{dt:.1f}s]"
        )

    print(
        f"\nCycle terminé : {processed} paires ajoutées | "
        f"Policy={'prête' if policy.ready else 'en collecte'} ({policy.experience_count} exp.)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
