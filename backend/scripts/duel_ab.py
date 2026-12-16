"""Duel A vs B pour calibrer le modèle de goût (Bradley-Terry) à l'oreille.

    python -m scripts.duel_ab [--a A.mp3 --b B.mp3] [--pick a|b|tie]

Génère deux variantes contrastées dans `backend/data/prototypes/duels/current/`
(`A.wav` et `B.wav`) puis enregistre ton choix (`a`, `b`, ou `tie`) et met à jour
`taste_model.json`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import soundfile as sf

from app.config import settings
from app.critic import CriticProfile, TransitionCritic
from app.self_play import (
    BradleyTerryTasteModel,
    StemPolicyModel,
    record_duel,
    search_best_transition,
)
from app.stems import STEM_NAMES, StemUnavailable, separate_window
from app.transition_lab import LAB_SR, LabError, apply_cross_gain_to_stems, prepare_pair

DEFAULT_FOLDER = Path.home() / "Downloads" / "Telegram Desktop"
DUEL_DIR = settings.previews_dir.parent / "prototypes" / "duels" / "current"


def _load_critic() -> TransitionCritic:
    profile = settings.transition_model_path.with_name("critic_reference_profile.json")
    if profile.is_file():
        return TransitionCritic(CriticProfile.from_json(json.loads(profile.read_text(encoding="utf-8"))))
    return TransitionCritic()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--pick", choices=("a", "b", "tie"), help="Enregistrer directement un vote sans prompt")
    args = parser.parse_args()

    if args.a and args.b:
        candidates = [(args.a, args.b)]
    else:
        tracks = sorted(DEFAULT_FOLDER.glob("*.mp3"))
        random.Random(args.seed).shuffle(tracks)
        candidates = [(tracks[i], tracks[i + 1]) for i in range(0, len(tracks) - 1, 2)]

    pair = None
    chosen = None
    for path_a, path_b in candidates:
        if not path_a.is_file() or not path_b.is_file():
            continue
        try:
            pair = prepare_pair(path_a, path_b, bars=args.bars, apply_cross_gain=False)
            chosen = (path_a, path_b)
            break
        except LabError:
            continue
    if pair is None or chosen is None:
        print("Aucune paire compatible trouvée.")
        return 1

    path_a, path_b = chosen
    try:
        raw_a = separate_window(pair.a_raw, pair.sr)
        raw_b = separate_window(pair.b_raw, pair.sr)
    except StemUnavailable as error:
        print(f"Stems indisponibles : {error}")
        return 2

    gained_a, gained_b = apply_cross_gain_to_stems(raw_a, raw_b, pair)
    stems_a: dict[str, object] = {}
    stems_b: dict[str, object] = {}
    for name in STEM_NAMES:
        stems_a[name], stems_b[name] = pair.place(gained_a[name], pair.stretch_b(gained_b[name]))

    critic = _load_critic()
    taste = BradleyTerryTasteModel.load()
    policy = StemPolicyModel.load()
    best, ranked = search_best_transition(
        pair,
        stems_a,  # type: ignore[arg-type]
        stems_b,  # type: ignore[arg-type]
        critic,
        policy=policy,
        taste_model=taste,
        n_candidates=12,
        seed=args.seed,
    )
    # Choisit un challenger assez éloigné de `best` pour que le duel soit audible.
    challenger = ranked[min(len(ranked) - 1, max(1, len(ranked) // 2))]

    DUEL_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(DUEL_DIR / "A.wav", best.mix.T, LAB_SR, subtype="PCM_16")
    sf.write(DUEL_DIR / "B.wav", challenger.mix.T, LAB_SR, subtype="PCM_16")
    meta = {
        "pair": f"{path_a.name} -> {path_b.name}",
        "A_score": round(best.total_score, 4),
        "B_score": round(challenger.total_score, 4),
        "A_vocal_overlap": round(best.plan.vocal_overlap, 4),
        "B_vocal_overlap": round(challenger.plan.vocal_overlap, 4),
    }
    (DUEL_DIR / "duel.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Duel prêt : {path_a.stem} -> {path_b.stem}")
    print(f"  A : {DUEL_DIR / 'A.wav'} (score {best.total_score:.3f}, voc {best.plan.vocal_overlap:.3f})")
    print(f"  B : {DUEL_DIR / 'B.wav'} (score {challenger.total_score:.3f}, voc {challenger.plan.vocal_overlap:.3f})")

    pick = args.pick
    if pick is None:
        answer = input("Ton choix après écoute [a / b / tie / q] : ").strip().lower()
        if answer not in ("a", "b", "tie"):
            print("Duel non enregistré.")
            return 0
        pick = answer

    updated = record_duel(
        f"{path_a.stem} -> {path_b.stem}",
        best.outcome_features,
        challenger.outcome_features,
        pick,
    )
    print(
        f"Vote '{pick}' enregistré | duels={updated.duel_count} | "
        f"modèle de goût={'prêt' if updated.ready else 'en collecte'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
