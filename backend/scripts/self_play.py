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
    RECENT_HISTORY_WINDOW,
    BradleyTerryTasteModel,
    StemPolicyModel,
    evaluate_candidate,
    extract_pair_features,
    load_jsonl,
    record_experience,
    search_best_transition,
)
from app.stem_mix import StemAction, action_signature
from app.stems import STEM_NAMES, StemUnavailable, separate_window
from app.transition_lab import LabError, prepare_pair


def _load_critic(strict_factor: float = 1.0) -> TransitionCritic:
    profile_path = settings.transition_model_path.with_name("critic_reference_profile.json")
    profile = (
        CriticProfile.from_json(json.loads(profile_path.read_text(encoding="utf-8")))
        if profile_path.is_file()
        else CriticProfile()
    )
    if strict_factor != 1.0:
        tightened = {
            key: (max(1e-5, tol * strict_factor), max(1e-4, scale * strict_factor))
            for key, (tol, scale) in profile.limits.items()
        }
        profile = CriticProfile(
            limits=tightened,
            source=f"{profile.source}*strict({strict_factor:.2f})",
            references=profile.references,
        )
    return TransitionCritic(profile)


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
    parser.add_argument("--duration-minutes", type=float, default=0.0, help="Durée max en minutes (0 = illimité, borné par --pairs)")
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--strict-critic", type=float, default=1.0, help="Multiplicateur des tolérances du critique (< 1.0 = plus sévère)")
    parser.add_argument("--min-critic", type=float, default=0.0, help="Score critique minimal pour enregistrer une expérience")
    parser.add_argument("--min-score", type=float, default=0.0, help="Score total minimal pour enregistrer une expérience")
    parser.add_argument("--originality", type=float, default=0.0, help="Intensité d'exploration créative (0.0 = standard, 1.0 = forte)")
    parser.add_argument("--focus-keywords", type=str, default="", help="Mots-clés prioritaires séparés par des virgules (ex. artistes Amapiano)")
    parser.add_argument("--allow-retrain-8d", action="store_true", help="Autorise le réentraînement des paires encore en ancien format 8D/10-features")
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
    keywords = [k.strip().lower() for k in args.focus_keywords.split(",") if k.strip()]
    if keywords:
        def _is_focus(p: Path) -> bool:
            low = p.name.lower()
            return any(k in low for k in keywords)

        both_focus = [pair for pair in all_pairs if _is_focus(pair[0]) and _is_focus(pair[1])]
        one_focus = [pair for pair in all_pairs if _is_focus(pair[0]) ^ _is_focus(pair[1])]
        other_pairs = [pair for pair in all_pairs if not _is_focus(pair[0]) and not _is_focus(pair[1])]
        rng.shuffle(both_focus)
        rng.shuffle(one_focus)
        rng.shuffle(other_pairs)
        interleaved: list[tuple[Path, Path]] = []
        i_b = i_1 = i_o = 0
        while i_b < len(both_focus) or i_1 < len(one_focus) or i_o < len(other_pairs):
            for _ in range(2):
                if i_b < len(both_focus):
                    interleaved.append(both_focus[i_b])
                    i_b += 1
            if i_1 < len(one_focus):
                interleaved.append(one_focus[i_1])
                i_1 += 1
            if i_o < len(other_pairs) and (i_b >= len(both_focus) or len(interleaved) % 4 == 3):
                interleaved.append(other_pairs[i_o])
                i_o += 1
        all_pairs = interleaved
    else:
        rng.shuffle(all_pairs)

    known_labels = {
        str(row.get("pair", ""))
        for row in load_jsonl(EXPERIENCES_PATH)
        if not args.allow_retrain_8d
        or (len(row.get("action", [])) >= 11 and len(row.get("pair_features", [])) >= 11)
    }

    critic = _load_critic(args.strict_critic)
    taste = BradleyTerryTasteModel.load()
    policy = StemPolicyModel.load()
    deadline = (
        time.monotonic() + args.duration_minutes * 60.0
        if args.duration_minutes > 0.0
        else None
    )
    print(
        f"Bibliothèque : {len(tracks)} titres ({len(all_pairs)} paires possibles, "
        f"{len(known_labels)} déjà apprises) | Policy={'prête' if policy.ready else 'prior'} "
        f"({policy.experience_count} exp.), Goût={'prêt' if taste.ready else 'neutre'} "
        f"({taste.duel_count} duels) | strict={args.strict_critic:.2f}, "
        f"min_crit={args.min_critic:.2f}, orig={args.originality:.2f}, cand={args.candidates}",
        flush=True,
    )

    processed = 0
    rejected = 0
    recent_sigs: list[str] = [
        action_signature(StemAction.from_vector(row["action"]))
        for row in load_jsonl(EXPERIENCES_PATH)[-RECENT_HISTORY_WINDOW:]
        if isinstance(row.get("action"), list)
    ]
    for path_a, path_b in all_pairs:
        if deadline is not None:
            if time.monotonic() >= deadline:
                break
        elif processed >= args.pairs:
            break
        label = f"{path_a.stem} -> {path_b.stem}"
        if label in known_labels:
            continue
        try:
            pair = prepare_pair(path_a, path_b, bars=args.bars)
        except (LabError, OSError, ValueError):
            continue

        t0 = time.perf_counter()
        try:
            raw_a = separate_window(pair.a_raw, pair.sr)
            raw_b = separate_window(pair.b_raw, pair.sr)
        except StemUnavailable as error:
            print(f"Arrêt : {error}", flush=True)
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
            seed=seed + processed + rejected,
            originality=args.originality,
            recent_signatures=recent_sigs,
        )
        dt = time.perf_counter() - t0
        pol_txt = f" | pol={policy_eval.total_score:.3f}" if policy_eval is not None else ""
        if best.report.overall < args.min_critic or best.total_score < args.min_score:
            rejected += 1
            print(
                f"[REJETÉ #{rejected}] {path_a.stem[:24]} -> {path_b.stem[:24]} "
                f"| score={best.total_score:.3f} (min {args.min_score:.2f}), "
                f"voc={best.plan.vocal_overlap:.3f}, "
                f"crit={best.report.overall:.3f} (min {args.min_critic:.2f}) [{dt:.1f}s]",
                flush=True,
            )
            continue

        policy = record_experience(label, pair_features, best)
        recent_sigs = [*recent_sigs, action_signature(best.action)][-RECENT_HISTORY_WINDOW:]
        known_labels.add(label)
        processed += 1
        target_txt = (
            f"{int((deadline - time.monotonic()) // 60)}m rest."
            if deadline is not None
            else f"{processed}/{args.pairs}"
        )
        print(
            f"[{processed} | {target_txt}] {path_a.stem[:24]} -> {path_b.stem[:24]} "
            f"| prior={baseline.total_score:.3f}{pol_txt} -> best={best.total_score:.3f} "
            f"(voc={best.plan.vocal_overlap:.3f}, crit={best.report.overall:.3f}, {action_signature(best.action)}) [{dt:.1f}s]",
            flush=True,
        )

    print(
        f"\nCycle terminé : {processed} paires ajoutées ({rejected} rejetées par critique) | "
        f"Policy={'prête' if policy.ready else 'en collecte'} ({policy.experience_count} exp.)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
