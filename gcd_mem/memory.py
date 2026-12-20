"""Cross-Temporal Paired Discriminative Memory (Section IV-B and Section V-A).

Implements:
  - Unit reference embeddings and round prototypes in Eq. (4)
  - Prototype separation delta_j, discriminative vector d_j, and score s_j(x) in Eq. (5)
  - Event-count-weighted Merge in Eq. (6), Insert, and diversity-maximizing Replace in Eq. (7)
  - Memory approximation error Gamma_c(n) in Eq. (22) (Proposition 1)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

EPS_NORM = 1e-8
SEPARATION_FLOOR = 1e-3  # epsilon = 10^{-3} in Eq. (5)


def unit_np(v: np.ndarray, eps: float = EPS_NORM) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


@torch.no_grad()
def compute_reference_embeddings(
    ref_encoder: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute e(x) = unit(f_ref(x)) in Eq. (4)."""
    if len(X) == 0:
        out_dim = getattr(ref_encoder, "hidden_dim", 64)
        return np.empty((0, out_dim), dtype=np.float32)
    ref_encoder.eval()
    parts = []
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32, device=device)
        eb = ref_encoder(xb).detach().cpu().numpy()
        parts.append(unit_np(eb))
    return np.concatenate(parts, axis=0).astype(np.float32)


def compute_class_prototypes(embeddings: np.ndarray, labels: np.ndarray, num_classes: int = 6) -> Dict[int, np.ndarray]:
    """Compute unit-normalized class prototypes m_{i,y}^t in Eq. (4)."""
    protos: Dict[int, np.ndarray] = {}
    if len(labels) == 0:
        return protos
    for y in range(num_classes):
        mask = labels == y
        if not np.any(mask):
            continue
        mean_vec = embeddings[mask].mean(axis=0)
        if float(np.linalg.norm(mean_vec)) > EPS_NORM:
            protos[y] = unit_np(mean_vec)
    return protos


@dataclass
class PairedMemoryEntry:
    """Single paired normal-attack memory slot j in M_{ic}^t."""
    entry_id: str
    source_station: str
    attack_class: int
    m_nor: np.ndarray       # unit normal-traffic endpoint m_j^{nor} in R^d
    m_atk: np.ndarray       # unit attack endpoint m_j^{atk} in R^d
    e_nor: int              # distinct normal event count E_j^{nor}
    e_atk: int              # distinct attack event count E_j^{atk}
    timestamp: int          # latest observation round t_j
    mode_hint: int = -1     # optional mode tag for Section VI-D capacity diagnostics

    @property
    def delta(self) -> float:
        """Cosine dissimilarity delta_j = 1 - (m_j^{nor})^T m_j^{atk} in Eq. (5)."""
        cos_val = float(np.clip(np.dot(self.m_nor, self.m_atk), -1.0, 1.0))
        return max(0.0, 1.0 - cos_val)

    @property
    def direction(self) -> np.ndarray:
        """Discriminative vector d_j = (m_j^{atk} - m_j^{nor}) / max(delta_j, epsilon) in Eq. (5)."""
        denom = max(self.delta, SEPARATION_FLOOR)
        return ((self.m_atk - self.m_nor) / denom).astype(np.float32)

    @property
    def unit_direction(self) -> np.ndarray:
        """Unit discriminative direction u_j = unit(d_j) used for memory matching and replacement."""
        return unit_np(self.m_atk - self.m_nor)

    def score_windows(self, ref_embeddings: np.ndarray) -> np.ndarray:
        """Discriminative score s_j(x) = e(x)^T d_j in Eq. (5)."""
        return (ref_embeddings @ self.direction).astype(np.float32)


class PairedMemoryBank:
    """Edge-server bounded paired discriminative memory bank across stations in N_b (Section IV-B2)."""

    def __init__(self, capacity: int = 3, tau_sim: float = 0.95):
        if capacity < 1:
            raise ValueError("Memory slot capacity n must be >= 1")
        self.capacity = int(capacity)
        self.tau_sim = float(tau_sim)
        self._banks: Dict[Tuple[str, int], List[PairedMemoryEntry]] = {}
        self._next_id = 0

    def snapshot_for_target(
        self,
        target_station: str,
        attack_class: int,
        edge_members: Sequence[str],
    ) -> List[PairedMemoryEntry]:
        """Retrieve all start-of-round class-c entries from peer stations in N_b \\ {i}."""
        retrieved: List[PairedMemoryEntry] = []
        for s in sorted(edge_members):
            if s == target_station:
                continue
            slots = self._banks.get((s, int(attack_class)), ())
            for entry in sorted(slots, key=lambda e: (e.timestamp, e.entry_id)):
                retrieved.append(copy.deepcopy(entry))
        return retrieved

    def update_slot(
        self,
        source_station: str,
        attack_class: int,
        m_nor: np.ndarray,
        m_atk: np.ndarray,
        e_nor: int,
        e_atk: int,
        round_id: int,
        mode_hint: int = -1,
    ) -> str:
        """Apply Merge (Eq. 6), Insert, or Replace (Eq. 7) to M_{ic}^t."""
        if e_nor <= 0 or e_atk <= 0:
            return "skipped"
        m_nor_u = unit_np(m_nor)
        m_atk_u = unit_np(m_atk)
        if float(np.linalg.norm(m_atk_u - m_nor_u)) <= EPS_NORM:
            return "skipped"

        self._next_id += 1
        incoming = PairedMemoryEntry(
            entry_id=f"{source_station}_c{attack_class}_r{round_id}_{self._next_id}",
            source_station=source_station,
            attack_class=int(attack_class),
            m_nor=m_nor_u,
            m_atk=m_atk_u,
            e_nor=int(e_nor),
            e_atk=int(e_atk),
            timestamp=int(round_id),
            mode_hint=int(mode_hint),
        )

        key = (source_station, int(attack_class))
        bank = self._banks.setdefault(key, [])
        if not bank:
            bank.append(incoming)
            return "insert"

        u_new = incoming.unit_direction
        sims = [float(np.dot(entry.unit_direction, u_new)) for entry in bank]
        j_star = int(np.argmax(sims))
        sigma_max = sims[j_star]

        # 1. Merge: Eq. (6)
        if sigma_max >= self.tau_sim:
            target = bank[j_star]
            target.m_nor = unit_np(target.e_nor * target.m_nor + incoming.e_nor * incoming.m_nor)
            target.m_atk = unit_np(target.e_atk * target.m_atk + incoming.e_atk * incoming.m_atk)
            target.e_nor += incoming.e_nor
            target.e_atk += incoming.e_atk
            target.timestamp = max(target.timestamp, incoming.timestamp)
            if incoming.mode_hint >= 0:
                target.mode_hint = incoming.mode_hint
            return "merge"

        # 2. Insert
        if len(bank) < self.capacity:
            bank.append(incoming)
            return "insert"

        # 3. Replace: Eq. (7) — evict k* in M minimizing || sum_{j in M+} u_j - u_k ||_2^2
        m_plus = bank + [incoming]
        u_sum = np.sum([e.unit_direction for e in m_plus], axis=0)
        norms_sq = [
            float(np.sum((u_sum - bank[k].unit_direction) ** 2))
            for k in range(len(bank))
        ]
        k_star = int(np.argmin(norms_sq))
        bank.pop(k_star)
        bank.append(incoming)
        return "replace"

    def total_prototype_scalars(self) -> int:
        """Count stored prototype scalars across all active slots (at most 2 |N_b| C n d)."""
        return sum(2 * len(entry.m_nor) for slots in self._banks.values() for entry in slots)


def margin_approximation_bound(
    ref_entries: Sequence[PairedMemoryEntry],
    ref_weights: np.ndarray,
    approx_entries: Sequence[PairedMemoryEntry],
    kappa: float = 4.0,
) -> float:
    """Compute Gamma_c(n) = kappa * sum_{j in H_c^{ref}} w_{jc} || d_j - d_{pi(j)}^{(n)} ||_2 in Eq. (22)."""
    if not ref_entries or len(ref_weights) == 0:
        return 0.0
    if not approx_entries:
        zeta = [float(np.linalg.norm(e.direction)) for e in ref_entries]
    else:
        approx_dirs = np.stack([e.direction for e in approx_entries], axis=0)
        zeta = [
            float(np.min(np.linalg.norm(approx_dirs - e.direction[None, :], axis=1)))
            for e in ref_entries
        ]
    return float(kappa * np.dot(ref_weights[: len(zeta)], np.asarray(zeta, dtype=np.float64)))
