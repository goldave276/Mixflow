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

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.special import erf

from .stem_mix import StemAction

if TYPE_CHECKING:
    from torch import nn

TEMPORAL_STEPS = 32
TEMPORAL_CHANNELS = 8  # 4 stems A + 4 stems B
PAIR_SCALAR_DIM = 10
LOOKAHEAD_DIM = 4
ACTION_DIM = 12
EXPECTED_WEIGHT_KEYS = (
    "low",
    "span",
    "temporal_encoder.0.weight",
    "temporal_encoder.0.bias",
    "temporal_encoder.2.weight",
    "temporal_encoder.2.bias",
    "head.0.weight",
    "head.0.bias",
    "head.2.weight",
    "head.2.bias",
    "head.4.weight",
    "head.4.bias",
)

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


def _gelu_np(x: np.ndarray) -> np.ndarray:
    """Activation GELU exacte (équivalente à `nn.GELU()` par défaut) sans importer PyTorch."""
    val = np.asarray(x, dtype=np.float64)
    return (0.5 * val * (1.0 + erf(val / np.sqrt(2.0)))).astype(np.float32)


def _conv1d_k3_pad1_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Convolution 1D noyau 3 padding 1 en NumPy pur (`x: (C_in, L)`, `weight: (C_out, C_in, 3)`)."""
    padded = np.pad(x.astype(np.float32, copy=False), ((0, 0), (1, 1)), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=1)
    out = np.einsum("oik,ilk->ol", weight.astype(np.float32, copy=False), windows)
    return (out + bias.astype(np.float32, copy=False)[:, None]).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Sigmoïde numériquement stable en float32."""
    z = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _build_torch_policy_net(
    scalar_dim: int = PAIR_SCALAR_DIM,
    lookahead_dim: int = LOOKAHEAD_DIM,
    hidden_dim: int = 48,
) -> nn.Module:
    """Construit le module PyTorch `StemPolicyNet` uniquement lors de l'entraînement ou l'export ONNX."""
    import torch
    from torch import nn as torch_nn

    class _StemPolicyNet(torch_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.temporal_encoder = torch_nn.Sequential(
                torch_nn.Conv1d(TEMPORAL_CHANNELS, 16, kernel_size=3, padding=1),
                torch_nn.GELU(),
                torch_nn.Conv1d(16, 24, kernel_size=3, padding=1),
                torch_nn.GELU(),
                torch_nn.AdaptiveAvgPool1d(4),
                torch_nn.Flatten(),
            )
            temporal_out_dim = 24 * 4
            in_dim = temporal_out_dim + scalar_dim + lookahead_dim
            self.head = torch_nn.Sequential(
                torch_nn.Linear(in_dim, hidden_dim),
                torch_nn.GELU(),
                torch_nn.Linear(hidden_dim, hidden_dim),
                torch_nn.GELU(),
                torch_nn.Linear(hidden_dim, ACTION_DIM),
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

    return _StemPolicyNet()


def build_torch_policy_net_from_weights(weights: Mapping[str, np.ndarray]) -> nn.Module:
    """Charge un dictionnaire de poids NumPy dans un module PyTorch prêt pour comparaison ou export."""
    import torch

    net = _build_torch_policy_net()
    state = net.state_dict()
    restored: dict[str, torch.Tensor] = {}
    for key, ref_tensor in state.items():
        if key not in weights:
            raise ValueError(f"Clé manquante dans le modèle : {key}")
        restored[key] = torch.tensor(weights[key], dtype=ref_tensor.dtype)
    net.load_state_dict(restored)
    net.eval()
    return net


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
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Entraîne `StemPolicyNet` (import PyTorch paresseux) et renvoie `(weights_np, mean, scale)`."""
    import torch

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = scalars.mean(axis=0).astype(np.float32)
    std = scalars.std(axis=0).astype(np.float32)
    scale = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    x_norm = ((scalars - mean) / scale).astype(np.float32)

    net = _build_torch_policy_net().to(device)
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
    weights_np = {
        name: tensor.detach().cpu().numpy().astype(np.float32, copy=True)
        for name, tensor in net.state_dict().items()
    }
    return weights_np, mean, scale


def _extract_numpy_weights(weights: Mapping[str, np.ndarray] | object) -> dict[str, np.ndarray]:
    if isinstance(weights, Mapping):
        return {name: np.asarray(arr, dtype=np.float32) for name, arr in weights.items()}
    state_dict_fn = getattr(weights, "state_dict", None)
    if callable(state_dict_fn):
        return {
            name: np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)
            for name, tensor in state_dict_fn().items()
        }
    raise TypeError("weights doit être un dictionnaire de tableaux NumPy ou un module PyTorch")


def predict_action(
    weights: Mapping[str, np.ndarray] | object,
    mean: np.ndarray,
    scale: np.ndarray,
    pair_features: Sequence[float],
    envelopes: np.ndarray | None = None,
    lookahead: Sequence[float] | None = None,
) -> StemAction:
    """Inférence pure NumPy (0 import PyTorch) retournant un `StemAction` borné."""
    w = _extract_numpy_weights(weights)
    mean_arr = np.asarray(mean, dtype=np.float32)
    scale_arr = np.asarray(scale, dtype=np.float32)
    x_norm = ((np.asarray(pair_features, dtype=np.float32) - mean_arr) / scale_arr).reshape(-1)
    env = (
        np.zeros((TEMPORAL_CHANNELS, TEMPORAL_STEPS), dtype=np.float32)
        if envelopes is None
        else np.asarray(envelopes, dtype=np.float32).reshape(TEMPORAL_CHANNELS, TEMPORAL_STEPS)
    )
    look = (
        np.zeros((LOOKAHEAD_DIM,), dtype=np.float32)
        if lookahead is None
        else np.asarray(lookahead, dtype=np.float32).reshape(-1)
    )

    h = _gelu_np(_conv1d_k3_pad1_np(env, w["temporal_encoder.0.weight"], w["temporal_encoder.0.bias"]))
    h = _gelu_np(_conv1d_k3_pad1_np(h, w["temporal_encoder.2.weight"], w["temporal_encoder.2.bias"]))
    if h.shape[1] % 4 == 0:
        t_feat = h.reshape(24, 4, h.shape[1] // 4).mean(axis=2).reshape(-1)
    else:
        length = h.shape[1]
        pooled = [
            h[:, int(np.floor(i * length / 4)) : int(np.ceil((i + 1) * length / 4))].mean(axis=1)
            for i in range(4)
        ]
        t_feat = np.stack(pooled, axis=1).reshape(-1)

    combined = np.concatenate([t_feat, x_norm, look]).astype(np.float32)
    z = _gelu_np(w["head.0.weight"] @ combined + w["head.0.bias"])
    z = _gelu_np(w["head.2.weight"] @ z + w["head.2.bias"])
    logits = w["head.4.weight"] @ z + w["head.4.bias"]
    unit = _sigmoid_np(logits)
    vec = w["low"] + unit * w["span"]
    return StemAction.from_vector(vec)


def export_state_dict_json(weights: Mapping[str, np.ndarray] | object) -> dict[str, list[object]]:
    """Sérialise les poids NumPy ou PyTorch en JSON portable sans pickle."""
    if isinstance(weights, Mapping):
        return {name: np.asarray(arr, dtype=np.float32).tolist() for name, arr in weights.items()}
    state_dict_fn = getattr(weights, "state_dict", None)
    if callable(state_dict_fn):
        return {name: tensor.detach().cpu().tolist() for name, tensor in state_dict_fn().items()}
    raise TypeError("weights doit être un dictionnaire de tableaux NumPy ou un module PyTorch")


def load_state_dict_json(payload: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Reconstruit le dictionnaire de poids NumPy depuis un JSON sans importer PyTorch."""
    restored: dict[str, np.ndarray] = {}
    for key in EXPECTED_WEIGHT_KEYS:
        if key not in payload:
            raise ValueError(f"Clé manquante dans le modèle : {key}")
        restored[key] = np.asarray(payload[key], dtype=np.float32)
    return restored


def export_policy_onnx(weights: Mapping[str, np.ndarray] | object, output_path: Path) -> Path:
    """Exporte la policy en graphe ONNX (import PyTorch paresseux)."""
    import torch

    net = (
        build_torch_policy_net_from_weights(weights)
        if isinstance(weights, Mapping)
        else weights
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.eval()  # type: ignore[attr-defined]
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
