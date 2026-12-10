"""Réseau PyTorch pour la Policy de transition par stems (Phase 12A).

Remplace la régression linéaire `Ridge` par un modèle neuronal compact :
- Encodeur Conv1D léger sur les enveloppes temporelles des 4 stems de A et B
  (shape `(8, 32)` : drums/bass/other/vocals de A puis B sur 32 pas temporels).
- Encodeur MLP sur les 10 descripteurs scalaires de la paire (A, B) + 4 scalaires
  optionnels de lookahead sur le morceau suivant C.
- Sortie bornée directement sur les 8 paramètres continus de `StemAction`.

Conçu pour s'entraîner rapidement sur RTX 3050 (4 Go VRAM) ou CPU, et s'exécuter
en inférence en quelques millisecondes (CPU ou export ONNX).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .stem_mix import StemAction

TEMPORAL_STEPS = 32
TEMPORAL_CHANNELS = 8  # 4 stems A + 4 stems B
PAIR_SCALAR_DIM = 10
LOOKAHEAD_DIM = 4
ACTION_DIM = 12

# Bornes exactes alignées sur `StemAction.clamped()` (8 base + 4 outils FX créatifs).
ACTION_LOW = np.asarray(
    [0.25, 4.0, 0.25, 2.0, 0.25, 0.125, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
ACTION_HIGH = np.asarray(
    [0.75, 8.0, 0.75, 6.0, 1.0, 1.0, 0.875, 10.0, 1.0, 1.0, 1.0, 4.0],
    dtype=np.float32,
)


def extract_temporal_envelopes(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    start: int,
    end: int,
    steps: int = TEMPORAL_STEPS,
) -> np.ndarray:
    """Extrait les enveloppes RMS normalisées `(8, steps)` des 4 stems A et B."""
    stem_order = ("drums", "bass", "other", "vocals")
    channels: list[np.ndarray] = []
    for stems in (stems_a, stems_b):
        for name in stem_order:
            arr = stems[name]
            seg = arr[:, max(0, start) : min(arr.shape[1], end)]
            if seg.size == 0:
                channels.append(np.zeros(steps, dtype=np.float32))
                continue
            mono = np.mean(seg, axis=0).astype(np.float32)
            usable = max(steps, mono.size)
            if mono.size < steps:
                mono = np.pad(mono, (0, steps - mono.size))
            hop = max(1, usable // steps)
            trimmed = mono[: steps * hop]
            rms = np.sqrt(np.mean(trimmed.reshape(steps, hop) ** 2, axis=1))
            peak = float(np.percentile(rms, 95))
            if peak > 1e-6:
                rms = np.clip(rms / peak, 0.0, 1.0)
            else:
                rms = np.zeros(steps, dtype=np.float32)
            channels.append(rms.astype(np.float32))
    return np.stack(channels, axis=0)


class StemPolicyNet(nn.Module):
    """Réseau hybride Conv1D (temporel) + MLP (paire + lookahead C) -> StemAction."""

    def __init__(
        self,
        scalar_dim: int = PAIR_SCALAR_DIM,
        lookahead_dim: int = LOOKAHEAD_DIM,
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(TEMPORAL_CHANNELS, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        temporal_out_dim = 24 * 4
        in_dim = temporal_out_dim + scalar_dim + lookahead_dim
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )
        self.register_buffer("low", torch.from_numpy(ACTION_LOW))
        self.register_buffer("span", torch.from_numpy(ACTION_HIGH - ACTION_LOW))

    def forward(
        self,
        scalars: torch.Tensor,
        envelopes: torch.Tensor,
        lookahead: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = self.temporal_encoder(envelopes)
        combined = torch.cat([t_feat, scalars, lookahead], dim=-1)
        unit = torch.sigmoid(self.head(combined))
        return self.low + unit * self.span


def train_policy_net(
    scalars: np.ndarray,
    envelopes: np.ndarray,
    lookahead: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[StemPolicyNet, np.ndarray, np.ndarray]:
    """Entraîne `StemPolicyNet` sur les expériences pondérées et renvoie `(net, mean, scale)`."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = scalars.mean(axis=0).astype(np.float32)
    std = scalars.std(axis=0).astype(np.float32)
    scale = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    x_norm = ((scalars - mean) / scale).astype(np.float32)

    net = StemPolicyNet().to(device)
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    t_x = torch.from_numpy(x_norm).to(device)
    t_env = torch.from_numpy(envelopes.astype(np.float32)).to(device)
    t_look = torch.from_numpy(lookahead.astype(np.float32)).to(device)
    t_y = torch.from_numpy(targets.astype(np.float32)).to(device)
    t_w = torch.from_numpy(weights.astype(np.float32)).to(device).unsqueeze(-1)

    span_t = torch.from_numpy((ACTION_HIGH - ACTION_LOW).astype(np.float32)).to(device)
    for _ in range(max(1, epochs)):
        optimizer.zero_grad(set_to_none=True)
        pred = net(t_x, t_env, t_look)
        # Normalise l'erreur par l'amplitude de chaque dimension d'action.
        diff = (pred - t_y) / span_t
        loss = torch.mean(t_w * (diff ** 2))
        loss.backward()
        optimizer.step()

    net.eval()
    net.cpu()
    return net, mean, scale


def predict_action(
    net: StemPolicyNet,
    mean: np.ndarray,
    scale: np.ndarray,
    pair_features: Sequence[float],
    envelopes: np.ndarray | None = None,
    lookahead: Sequence[float] | None = None,
) -> StemAction:
    """Inférence rapide CPU/ONNX-ready retournant un `StemAction` borné."""
    x = ((np.asarray(pair_features, dtype=np.float32) - mean) / scale).reshape(1, -1)
    env = (
        np.zeros((1, TEMPORAL_CHANNELS, TEMPORAL_STEPS), dtype=np.float32)
        if envelopes is None
        else envelopes.astype(np.float32).reshape(1, TEMPORAL_CHANNELS, TEMPORAL_STEPS)
    )
    look = (
        np.zeros((1, LOOKAHEAD_DIM), dtype=np.float32)
        if lookahead is None
        else np.asarray(lookahead, dtype=np.float32).reshape(1, LOOKAHEAD_DIM)
    )
    net.eval()
    with torch.inference_mode():
        out = net(
            torch.from_numpy(x),
            torch.from_numpy(env),
            torch.from_numpy(look),
        )
    vec = out[0].cpu().numpy()
    return StemAction.from_vector(vec)


def export_state_dict_json(net: StemPolicyNet) -> dict[str, list[object]]:
    """Sérialise les poids PyTorch en JSON portable sans pickle."""
    return {name: tensor.detach().cpu().tolist() for name, tensor in net.state_dict().items()}


def load_state_dict_json(payload: dict[str, object]) -> StemPolicyNet:
    """Reconstruit `StemPolicyNet` depuis un dictionnaire JSON."""
    net = StemPolicyNet()
    state = net.state_dict()
    restored: dict[str, torch.Tensor] = {}
    for key, ref_tensor in state.items():
        if key not in payload:
            raise ValueError(f"Clé manquante dans le modèle PyTorch : {key}")
        restored[key] = torch.tensor(payload[key], dtype=ref_tensor.dtype)
    net.load_state_dict(restored)
    net.eval()
    return net


def export_policy_onnx(net: StemPolicyNet, output_path: Path) -> Path:
    """Exporte `StemPolicyNet` en graphe ONNX pour l'inférence CPU rapide en production."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.eval()
    dummy_scalars = torch.zeros((1, PAIR_SCALAR_DIM), dtype=torch.float32)
    dummy_env = torch.zeros((1, TEMPORAL_CHANNELS, TEMPORAL_STEPS), dtype=torch.float32)
    dummy_look = torch.zeros((1, LOOKAHEAD_DIM), dtype=torch.float32)
    torch.onnx.export(
        net,
        (dummy_scalars, dummy_env, dummy_look),
        str(output_path),
        input_names=["scalars", "envelopes", "lookahead"],
        output_names=["stem_action"],
        opset_version=17,
    )
    return output_path
