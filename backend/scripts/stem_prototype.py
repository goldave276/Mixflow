"""Prototype stems : même paire A->B, transition stéréo classique vs transition par stems.

    python -m scripts.stem_prototype --a "A.mp3" --b "B.mp3" [--bars 8]

Produit dans backend/data/prototypes/<A>__<B>/ :
  - baseline.wav : fondu stéréo + échange de basses (ce que fait déjà le moteur)
  - stems.wav    : automation séparée drums / bass / other / vocals
  - plan.json    : décisions et mesures (chevauchement vocal, score du critique)

À ÉCOUTER : le critique ne remplace pas l'oreille. C'est aussi le premier duel A/B.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import soundfile as sf

from app.config import settings
from app.critic import CriticProfile, TransitionCritic
from app.stem_mix import baseline_vocal_overlap, mix_stems, plan_stem_transition
from app.stems import STEM_NAMES, StemUnavailable, separate_window
from app.transition_lab import (
    LAB_SR,
    LabError,
    apply_cross_gain_to_pair,
    apply_cross_gain_to_stems,
    mix_baseline,
    prepare_pair,
)

DEFAULT_FOLDER = Path.home() / "Downloads" / "Telegram Desktop"
CANDIDATES = (
    ("01 - Asake - Amapiano.mp3", "01. Rema - FUN.mp3"),
    ("01 - BNXN - Outside.mp3", "01 - Asake - Amapiano.mp3"),
    ("01 - Asake - Active.mp3", "01. Seyi Vibez, Omah Lay - MY HEALER.mp3"),
    ("01. Davido - Be There Still.mp3", "01. Rema - FUN.mp3"),
)


def _slug(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:40]


def _critic() -> TransitionCritic:
    profile = settings.transition_model_path.with_name("critic_reference_profile.json")
    if profile.is_file():
        return TransitionCritic(CriticProfile.from_json(json.loads(profile.read_text(encoding="utf-8"))))
    return TransitionCritic()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--bars", type=int, default=8)
    args = parser.parse_args()

    pairs = (
        [(args.a, args.b)]
        if args.a and args.b
        else [(DEFAULT_FOLDER / a, DEFAULT_FOLDER / b) for a, b in CANDIDATES]
    )
    pair = None
    for path_a, path_b in pairs:
        if not path_a.is_file() or not path_b.is_file():
            continue
        try:
            pair = prepare_pair(path_a, path_b, bars=args.bars, apply_cross_gain=False)
        except LabError as error:
            print(f"Paire écartée ({path_a.stem} -> {path_b.stem}): {error}")
            continue
        break
    if pair is None:
        print("Aucune paire exploitable.")
        return 1
    print(f"Paire : {path_a.stem}  ->  {path_b.stem}")
    print(f"  grille A {60 / pair.period_a:.1f} BPM, B étiré x{pair.rate:.3f}, transition {pair.trans_beats} temps")

    started = time.perf_counter()
    try:
        raw_a = separate_window(pair.a_raw, pair.sr)
        raw_b = separate_window(pair.b_raw, pair.sr)
    except StemUnavailable as error:
        print(f"Stems indisponibles : {error}")
        return 2
    print(f"  séparation Demucs (2 fenêtres) : {time.perf_counter() - started:.1f}s")

    gained_a, gained_b = apply_cross_gain_to_stems(raw_a, raw_b, pair)
    timeline_a: dict[str, object] = {}
    timeline_b: dict[str, object] = {}
    for name in STEM_NAMES:
        timeline_a[name], timeline_b[name] = pair.place(gained_a[name], pair.stretch_b(gained_b[name]))
    stems_a = {name: timeline_a[name] for name in STEM_NAMES}  # type: ignore[misc]
    stems_b = {name: timeline_b[name] for name in STEM_NAMES}  # type: ignore[misc]

    plan = plan_stem_transition(pair, stems_a, stems_b)  # type: ignore[arg-type]
    stem_mix = mix_stems(stems_a, stems_b, plan)  # type: ignore[arg-type]
    baseline = mix_baseline(apply_cross_gain_to_pair(pair))
    base_overlap = baseline_vocal_overlap(pair, stems_a, stems_b)  # type: ignore[arg-type]

    critic = _critic()
    report_base = critic.score(baseline, LAB_SR)
    report_stem = critic.score(stem_mix, LAB_SR)

    out_dir = settings.previews_dir.parent / "prototypes" / f"{_slug(path_a)}__{_slug(path_b)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / "baseline.wav", baseline.T, LAB_SR, subtype="PCM_16")
    sf.write(out_dir / "stems.wav", stem_mix.T, LAB_SR, subtype="PCM_16")
    summary = {
        "a": path_a.name,
        "b": path_b.name,
        "bpm_a": round(60 / pair.period_a, 2),
        "rate_b": round(pair.rate, 4),
        "bars": args.bars,
        "vocal_plan": {
            "a_vocals_out_by_beat": plan.a_vocal_out_beat,
            "b_vocals_in_from_beat": plan.b_vocal_in_beat,
        },
        "vocal_overlap": {"baseline": round(base_overlap, 4), "stems": round(plan.vocal_overlap, 4)},
        "critic": {"baseline": report_base.to_json(), "stems": report_stem.to_json()},
    }
    (out_dir / "plan.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n  chevauchement vocal : baseline {base_overlap:.3f}  ->  stems {plan.vocal_overlap:.3f}")
    print(f"  voix de A coupées au temps {plan.a_vocal_out_beat:.0f}, voix de B admises dès le temps {plan.b_vocal_in_beat:.0f}")
    print(f"  critique (profil {report_base.profile_source}) : baseline {report_base.overall:.3f}  |  stems {report_stem.overall:.3f}")
    print(f"  maillons stems : {report_stem.to_json()['scores']}")
    print(f"\nÀ écouter : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
