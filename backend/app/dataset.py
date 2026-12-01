from __future__ import annotations

import json
from threading import Lock
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from typing import Any

from .schemas import ExampleResponse

FEEDBACK_RATINGS = frozenset({
    "signature",
    "clean",
    "needs_work",
    "avoid",
    # Compatibilité avec les exports v1 déjà présents chez l'utilisateur.
    "good",
    "bad",
})


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"} else ".bin"


class ExampleStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.audio_root = root / "audio"
        self.manifest = root / "manifest.jsonl"
        self.audio_root.mkdir(parents=True, exist_ok=True)

    def add(
        self,
        filename: str,
        content: bytes,
        label: str,
        role: str,
        source: str | None,
        notes: str | None,
    ) -> ExampleResponse:
        example_id = uuid4().hex
        stored_name = f"{example_id}{_safe_suffix(filename)}"
        (self.audio_root / stored_name).write_bytes(content)
        record = {
            "example_id": example_id,
            "filename": filename,
            "stored_file": str(Path("audio") / stored_name),
            "label": label.strip(),
            "role": role,
            "source": source,
            "notes": notes,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return ExampleResponse(
            example_id=example_id,
            filename=filename,
            label=label.strip(),
            role=role,  # type: ignore[arg-type]
            source=source,
            notes=notes,
        )


class TransitionFeedbackStore:
    """Small durable JSONL store for feedback emitted by the PWA."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = Lock()

    @staticmethod
    def _normalize(record: dict[str, Any]) -> dict[str, Any]:
        schema = record.get("schema")
        if schema is not None and schema != "mixflow.transition-feedback.v1":
            raise ValueError("Version de dataset feedback inconnue")
        if record.get("rating") not in FEEDBACK_RATINGS:
            raise ValueError(
                "Chaque feedback doit avoir une note DJ valide "
                "(signature, clean, needs_work ou avoid)"
            )
        if not isinstance(record.get("features"), dict) or not isinstance(
            record.get("decision"), dict
        ):
            raise ValueError("Chaque feedback doit contenir features et decision")
        normalized = dict(record)
        normalized["schema"] = "mixflow.transition-feedback.v1"
        normalized["id"] = str(normalized.get("id") or uuid4().hex)
        return normalized

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        by_id: dict[str, dict[str, Any]] = {}
        try:
            with self.path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        candidate = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(candidate, dict):
                        continue
                    try:
                        normalized = self._normalize(candidate)
                    except ValueError:
                        continue
                    by_id[normalized["id"]] = normalized
        except OSError:
            return []
        return list(by_id.values())

    def merge(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            merged = self.load()
            by_id = {record["id"]: record for record in merged}
            for record in records:
                normalized = self._normalize(record)
                by_id[normalized["id"]] = normalized
            merged = list(by_id.values())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in merged),
                encoding="utf-8",
            )
            temporary.replace(self.path)
            return merged
