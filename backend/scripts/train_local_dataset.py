from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.dataset import TransitionFeedbackStore
from app.transition_learning import RATING_TO_BINARY, TransitionPreferenceModel


def resolve_inputs(values: list[str]) -> list[Path]:
    if values:
        paths: list[Path] = []
        for value in values:
            candidate = Path(value).expanduser()
            if candidate.is_dir():
                paths.extend(sorted(candidate.glob("mixflow-ai-dataset*.jsonl")))
            elif "*" in value or "?" in value:
                paths.extend(sorted(candidate.parent.glob(candidate.name)))
            elif candidate.is_file():
                paths.append(candidate)
        return sorted(set(path.resolve() for path in paths))

    downloads = Path.home() / "Downloads"
    return sorted(downloads.glob("mixflow-ai-dataset*.jsonl"))


def load_unique_records(paths: list[Path]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                try:
                    normalized = TransitionFeedbackStore._normalize(record)
                except ValueError:
                    continue
                record_id = str(record.get("id") or f"{path.name}:{len(by_id)}")
                normalized["id"] = record_id
                by_id[record_id] = normalized
    return list(by_id.values())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Entraîne localement MixFlow sur les exports JSONL de feedbacks."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="fichiers, dossiers ou glob JSONL ; par défaut Downloads/mixflow-ai-dataset*.jsonl",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=settings.transition_model_path.with_name(
            "transition_feedback_dataset.jsonl"
        ),
    )
    args = parser.parse_args()

    paths = resolve_inputs(args.inputs)
    if not paths:
        parser.error("Aucun export JSONL MixFlow trouvé.")

    records = load_unique_records(paths)
    good = sum(RATING_TO_BINARY[record["rating"]] == "good" for record in records)
    bad = sum(RATING_TO_BINARY[record["rating"]] == "bad" for record in records)
    strategies = sorted(
        {
            str(record["decision"].get("strategy", ""))
            for record in records
            if record["decision"].get("strategy")
        }
    )
    if len(records) < 4 or good == 0 or bad == 0:
        parser.error("Le dataset doit contenir au moins 4 lignes et les deux classes good/bad.")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )

    model = TransitionPreferenceModel(settings.transition_model_path)
    good_count, bad_count, mode = model.fit(records)
    print(
        json.dumps(
            {
                "files": len(paths),
                "records": len(records),
                "good": good_count,
                "bad": bad_count,
                "strategies": len(strategies),
                "mode": mode,
                "model": str(settings.transition_model_path.resolve()),
                "dataset": str(args.output_jsonl.resolve()),
                "model_id": model.artifact_id,
                "model_version": model.model_version,
                "trained_at": model.trained_at,
                "dataset_digest": model.dataset_hash,
                "cv_roc_auc": model.cv_roc_auc,
                "cv_f1_bad": model.cv_f1_bad,
                "evaluation_folds": model.evaluation_folds,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
