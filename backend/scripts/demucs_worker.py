"""Worker Demucs persistant : charge `htdemucs` une seule fois en mémoire (GPU/CPU).

Protocole ligne-par-ligne sur stdin/stdout :
  Entrée : {"wav": "<chemin>", "out": "<dossier>"}
  Sortie : {"ok": true} ou {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs")
    model.to(device)
    model.eval()
    sources = list(model.sources)

    sys.stdout.write(json.dumps({"ready": True, "device": device}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            wav_path = Path(req["wav"])
            out_dir = Path(req["out"])
            shifts = max(0, int(req.get("shifts", 0)))
            use_fp16 = bool(req.get("fp16", True)) and device == "cuda"
            out_dir.mkdir(parents=True, exist_ok=True)

            audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
            tensor = torch.from_numpy(np.ascontiguousarray(audio.T)).unsqueeze(0).to(device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                separated = apply_model(
                    model,
                    tensor,
                    device=device,
                    shifts=shifts,
                    split=True,
                    overlap=0.25,
                    progress=False,
                )[0]
            separated_np = separated.float().cpu().numpy()
            del tensor, separated
            if device == "cuda":
                torch.cuda.empty_cache()
            for idx, name in enumerate(sources):
                sf.write(
                    out_dir / f"{name}.flac",
                    separated_np[idx].T,
                    sr,
                    format="FLAC",
                    subtype="PCM_24",
                )

            sys.stdout.write(json.dumps({"ok": True}) + "\n")
        except Exception as error:  # noqa: BLE001
            sys.stdout.write(json.dumps({"ok": False, "error": str(error)}) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
