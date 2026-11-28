from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .schemas import ExampleResponse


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
