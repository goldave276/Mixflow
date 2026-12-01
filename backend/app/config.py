from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


BACKEND_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    model_id: str = os.getenv("MIXFLOW_MODEL_ID", "laion/clap-htsat-unfused")
    model_local_only: bool = os.getenv("MIXFLOW_MODEL_LOCAL_ONLY", "0") == "1"
    # CLAP est réservé à un worker/machine mémoire suffisante. Le service web
    # Render ne doit pas le charger pendant l'entraînement interactif.
    enable_audio_embeddings: bool = os.getenv("MIXFLOW_ENABLE_CLAP", "0") == "1"
    sample_rate: int = int(os.getenv("MIXFLOW_SAMPLE_RATE", "48000"))
    render_sample_rate: int = int(os.getenv("MIXFLOW_RENDER_SAMPLE_RATE", "32000"))
    max_upload_bytes: int = int(
        os.getenv("MIXFLOW_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))
    )
    examples_dir: Path = BACKEND_ROOT / "data" / "examples"
    previews_dir: Path = BACKEND_ROOT / "data" / "previews"
    transition_dataset_path: Path = (
        BACKEND_ROOT / "data" / "models" / "transition_feedback_dataset.jsonl"
    )
    transition_model_path: Path = BACKEND_ROOT / "data" / "models" / "transition_preference.json"
    allowed_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "MIXFLOW_ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )


settings = Settings()
