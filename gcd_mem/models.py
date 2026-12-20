"""Sequence encoders, decoupled station detectors, and shared warm-up (Sections III-A and VI-A).

Each ADS-B ground station pairs:
  - a shared sequence encoder f_theta: R^{16 x 27} -> R^d (64-unit sequence representation + 81-dim window statistics, d = 145), and
  - a private classification head h_{phi_i}: R^d -> R^6 (145 -> 64 -> 6),
predicting window probabilities softmax(h_{phi_i}(f_theta(x))).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Iterable, Mapping
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WINDOW_LEN = 16
NUM_FEATURES = 27
SEQ_HIDDEN = 64
EMBED_DIM = SEQ_HIDDEN + 3 * NUM_FEATURES  # 64 + 81 = 145
NUM_CLASSES = 6  # {0: normal, 1: position, 2: altitude, 3: velocity, 4: replay, 5: flooding}

BACKBONE_SPECS = {
    "lstm": "Two-layer 64-unit LSTM",
    "cnn1d": "Three-layer causal 1D-CNN with a dilated third layer",
    "transformer": "Single-layer four-head 64-unit Transformer with sinusoidal positional encoding",
}


def stable_station_seed(seed: int, round_id: int, cid: str, salt: int = 997) -> int:
    """Deterministic per-station per-round RNG seed independent of PYTHONHASHSEED."""
    cid_crc = zlib.crc32(cid.encode("utf-8")) & 0xFFFFFFFF
    return int((int(seed) + int(round_id) * int(salt) + cid_crc) % (2**31 - 1))


def _window_stats(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free 81-dim window summary (mean, std, and start-to-end difference across 27 channels)."""
    mean = x.mean(dim=1)
    std = x.std(dim=1, unbiased=False)
    delta = x[:, -1, :] - x[:, 0, :]
    return torch.cat((mean, std, delta), dim=-1)


class LSTMEncoder(nn.Module):
    """Two-layer 64-unit LSTM encoder reading 16-frame ADS-B windows (57,088 parameters)."""

    def __init__(self, in_features: int = NUM_FEATURES, seq_dim: int = SEQ_HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = seq_dim + 3 * in_features
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=seq_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return torch.cat((out[:, -1, :], _window_stats(x)), dim=-1)


class CausalCNN1DEncoder(nn.Module):
    """Three-layer causal 1D-CNN with a dilated third layer (Bai et al., 2018)."""

    def __init__(self, in_features: int = NUM_FEATURES, seq_dim: int = SEQ_HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = seq_dim + 3 * in_features
        self.conv1 = nn.Conv1d(in_features, seq_dim, kernel_size=5)
        self.conv2 = nn.Conv1d(seq_dim, seq_dim, kernel_size=7)
        self.conv3 = nn.Conv1d(seq_dim, seq_dim, kernel_size=5, dilation=2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.transpose(1, 2)
        seq = self.dropout(F.relu(self.conv1(F.pad(seq, (4, 0)))))
        seq = self.dropout(F.relu(self.conv2(F.pad(seq, (6, 0)))))
        seq = self.conv3(F.pad(seq, (8, 0)))
        return torch.cat((seq[:, :, -1], _window_stats(x)), dim=-1)


class LightweightTransformerEncoder(nn.Module):
    """Single-layer four-head 64-unit Transformer encoder with sinusoidal positional encoding."""

    def __init__(self, in_features: int = NUM_FEATURES, seq_dim: int = SEQ_HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.seq_dim = seq_dim
        self.hidden_dim = seq_dim + 3 * in_features
        self.input_proj = nn.Linear(in_features, seq_dim)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=seq_dim,
            nhead=4,
            dim_feedforward=288,
            dropout=dropout,
            batch_first=True,
        )

    def _sinusoidal_encoding(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=dtype)[:, None]
        div = torch.exp(
            torch.arange(0, self.seq_dim, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / self.seq_dim)
        )
        angles = pos * div
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.input_proj(x)
        pe = self._sinusoidal_encoding(seq.size(1), seq.device, seq.dtype)
        encoded = self.encoder_layer(seq + pe)
        return torch.cat((encoded[:, -1, :], _window_stats(x)), dim=-1)


def build_encoder(backbone: str = "lstm", in_features: int = NUM_FEATURES, seq_dim: int = SEQ_HIDDEN) -> nn.Module:
    """Instantiate one of the three sequence encoders evaluated in Section VI."""
    key = backbone.lower()
    if key == "lstm":
        return LSTMEncoder(in_features=in_features, seq_dim=seq_dim)
    if key == "cnn1d":
        return CausalCNN1DEncoder(in_features=in_features, seq_dim=seq_dim)
    if key == "transformer":
        return LightweightTransformerEncoder(in_features=in_features, seq_dim=seq_dim)
    raise ValueError(f"Unsupported backbone {backbone!r}; expected one of {tuple(BACKBONE_SPECS)}")


class ClassificationHead(nn.Module):
    """Private station classification head h_{phi_i} (145 -> 64 -> 6, 9,734 parameters)."""

    def __init__(self, in_dim: int = EMBED_DIM, hidden_dim: int = SEQ_HIDDEN, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def penultimate(self, z: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc1(z))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.penultimate(z))


class Detector(nn.Module):
    """Decoupled ADS-B attack detector h_{phi_i}(f_theta(x)) (66,822 parameters for LSTM)."""

    def __init__(self, backbone: str = "lstm", embed_dim: int = EMBED_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone_name = backbone.lower()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.encoder = build_encoder(self.backbone_name)
        self.head = ClassificationHead(in_dim=self.encoder.hidden_dim, hidden_dim=SEQ_HIDDEN, num_classes=num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def encoder_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.encoder.state_dict().items()}

    def head_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def load_parts(self, encoder_state: Mapping[str, torch.Tensor], head_state: Mapping[str, torch.Tensor]) -> None:
        self.encoder.load_state_dict(encoder_state)
        self.head.load_state_dict(head_state)


def clone_state(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def weighted_average(
    states: Mapping[str, Mapping[str, torch.Tensor]],
    weights: Mapping[str, float],
) -> Dict[str, torch.Tensor]:
    """Sample-weighted parameter average."""
    ids = [cid for cid in sorted(states.keys()) if weights.get(cid, 0.0) > 0.0]
    if not ids:
        raise ValueError("Cannot aggregate an empty set of states")
    total = float(sum(weights[cid] for cid in ids))
    keys = list(states[ids[0]].keys())
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        acc = sum(states[cid][k].float() * (float(weights[cid]) / total) for cid in ids)
        out[k] = acc.to(dtype=states[ids[0]][k].dtype)
    return out


def hierarchical_aggregate(
    client_states: Mapping[str, Mapping[str, torch.Tensor]],
    client_counts: Mapping[str, int],
    edge_topology: Mapping[str, Iterable[str]],
) -> tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
    """Two-stage station -> edge -> cloud aggregation in Eq. (1)."""
    edge_states: Dict[str, Dict[str, torch.Tensor]] = {}
    edge_counts: Dict[str, float] = {}
    for edge_id, members in sorted(edge_topology.items()):
        active = [cid for cid in members if cid in client_states and client_counts.get(cid, 0) > 0]
        if not active:
            continue
        sub_states = {cid: client_states[cid] for cid in active}
        sub_weights = {cid: float(client_counts[cid]) for cid in active}
        edge_states[edge_id] = weighted_average(sub_states, sub_weights)
        edge_counts[edge_id] = sum(sub_weights.values())
    if not edge_states:
        raise ValueError("No participating edge servers in round")
    global_state = weighted_average(edge_states, edge_counts)
    return edge_states, global_state


def encoder_update_cosine(
    local_enc: Mapping[str, torch.Tensor],
    global_enc: Mapping[str, torch.Tensor],
    prev_global_enc: Mapping[str, torch.Tensor],
    eps: float = 1e-8,
) -> float:
    """Cosine similarity rho_i^t between local and global encoder updates in Eq. (9)."""
    dl_parts = []
    dg_parts = []
    for k in sorted(prev_global_enc.keys()):
        prev = prev_global_enc[k].detach().float().reshape(-1)
        dl_parts.append(local_enc[k].detach().float().reshape(-1) - prev)
        dg_parts.append(global_enc[k].detach().float().reshape(-1) - prev)
    dl = torch.cat(dl_parts)
    dg = torch.cat(dg_parts)
    denom = float(dl.norm() * dg.norm())
    if denom <= eps:
        return 0.0
    return float(torch.clamp(dl.dot(dg) / denom, -1.0, 1.0).item())


def freeze_reference_encoder(
    encoder_template: nn.Module,
    global_enc_state: Mapping[str, torch.Tensor],
    device: torch.device,
) -> nn.Module:
    """Create the frozen reference encoder f_ref from the warm-up global encoder theta_G^0."""
    ref = copy.deepcopy(encoder_template).to(device)
    ref.load_state_dict(global_enc_state)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def run_shared_warmup(
    model: Detector,
    stream,
    seed: int,
    lr: float,
    local_epochs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Day-1 (rounds 0..warmup_rounds-1) federated warm-up initializing theta_G^0 and private heads."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    global_state = clone_state(model.state_dict())

    for r in range(stream.warmup_rounds):
        updates: Dict[str, Dict[str, torch.Tensor]] = {}
        counts: Dict[str, int] = {}
        for cid in stream.clients:
            tr, fb, _ = stream.get_round_splits(cid, r)
            X_parts = [s.X for s in (tr, fb) if not s.empty]
            y_parts = [s.y for s in (tr, fb) if not s.empty]
            if not X_parts:
                continue
            X_np = np.concatenate(X_parts, axis=0)
            y_np = np.concatenate(y_parts, axis=0)

            model.load_state_dict(global_state)
            model.train()
            X_t = torch.as_tensor(X_np, dtype=torch.float32, device=device)
            y_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            rng = np.random.default_rng(stable_station_seed(seed, r, cid))
            for _ in range(local_epochs):
                perm = rng.permutation(len(X_np))
                for s in range(0, len(perm), batch_size):
                    ix = perm[s : s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(X_t[ix]), y_t[ix])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
            updates[cid] = clone_state(model.state_dict())
            counts[cid] = int(len(X_np))
        if updates:
            _, global_state = hierarchical_aggregate(updates, counts, stream.edges)

    return global_state
