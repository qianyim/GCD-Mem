"""Graph-Coordinated Knowledge Selection via a 3-Layer Shared Edge GNN (Section IV-C).

Implements the edge GNN psi_b operating across:
  1. Temporal Domain (t): directed consecutive same-source/class residual aggregation (Eq. 8)
  2. Spatial Domain (i): joint scoring of historical sources and local Anchor A (Eqs. 9-10)
  3. Class Domain (c): inter-class attention over locally observed attack classes V_i^t (Eq. 11)

Supports the GNN layer modes evaluated in Section VI-C:
  - 'full':          3-layer GNN (Temporal + Spatial + Class)
  - 'two_stage':     2-layer GNN (Temporal + Spatial, omitting Class-domain coordination)
  - 'one_stage':     1-layer Spatial GNN on current-period paired memories
  - 'fixed_weights': Frozen GNN with w_{A,c} = 0.5 and uniform weights 0.5 / k_c across H_c
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .memory import PairedMemoryEntry, unit_np


def compute_demand_score(
    event_count: int,
    current_proto: np.ndarray | None,
    prev_proto: np.ndarray | None,
) -> float:
    """Demand score q_y in Section IV-C1:
       q_y = max(1 / (1 + E_{i,y}^t), (1 - m_{i,y}^t . m_{i,y}^{prev}) / 2) in (0, 1].
    """
    scarcity = 1.0 / (1.0 + max(0, int(event_count)))
    if current_proto is None or prev_proto is None:
        shift = 0.0
    else:
        cos_sim = float(np.clip(np.dot(unit_np(current_proto), unit_np(prev_proto)), -1.0, 1.0))
        shift = 0.5 * (1.0 - cos_sim)
    return float(min(max(scarcity, shift), 1.0))


@dataclass
class ClassSummary:
    """Compact class summary S_i^t uploaded by station i to its edge server (Section IV-C1)."""
    prototypes: Dict[int, np.ndarray]           # m_{i,y}^t for observed classes y in Y
    event_counts: np.ndarray                    # E_{i,y}^t (shape 6)
    demand_scores: np.ndarray                   # q_y (shape 6)
    rep_event_embeddings: Dict[int, np.ndarray] # up to 16 unit event embeddings per observed class
    detector_response_stats: np.ndarray         # 4-dim summary of preceding detector confidence/entropy
    eligible_queries: List[int]                 # Q_i^t subset of {1..5}
    observed_attacks: List[int]                 # V_i^t = {c in {1..5} : E_{i,c}^t >= 1}
    encoder_alignment: float                    # rho_i^t in [-1, 1]


@dataclass
class QueryGraphCache:
    """Cached round-t station graph G_i^t at edge server b for exact feedback replay (Section V-B)."""
    station_id: str
    round_id: int
    gnn_version: int
    summary: ClassSummary
    retrieved_by_class: Dict[int, List[PairedMemoryEntry]]


def compute_relation_vector(
    entry: PairedMemoryEntry,
    target_atk_proto: np.ndarray,
    target_nor_proto: np.ndarray,
    rep_events: np.ndarray,
) -> np.ndarray:
    """Four-component spatial-edge relation vector r_{jc} in Section IV-C1:
       1. Cosine similarity of attack prototype m_j^{atk} to target attack prototype
       2. Cosine similarity of normal-traffic prototype m_j^{nor} to target normal prototype
       3. Mean signed score of entry j on the target's representative event embeddings
       4. Fraction of representative event embeddings with positive cosine similarity to either endpoint
    """
    sim_atk = float(np.clip(np.dot(entry.m_atk, target_atk_proto), -1.0, 1.0))
    sim_nor = float(np.clip(np.dot(entry.m_nor, target_nor_proto), -1.0, 1.0))
    if len(rep_events) == 0:
        mean_score = 0.0
        pos_frac = 0.0
    else:
        ev_scores = rep_events @ entry.direction
        mean_score = float(np.mean(ev_scores))
        pos_any = (rep_events @ entry.m_atk > 0.0) | (rep_events @ entry.m_nor > 0.0)
        pos_frac = float(np.mean(pos_any))
    return np.asarray([sim_atk, sim_nor, mean_score, pos_frac], dtype=np.float32)


class EdgeKnowledgeGNN(nn.Module):
    """Shared three-layer GNN psi_b at regional edge server b (Equations 8-11)."""

    def __init__(self, proto_dim: int = 64, hidden_dim: int = 16, mode: str = "full"):
        super().__init__()
        if mode not in ("full", "two_stage", "one_stage", "fixed_weights"):
            raise ValueError(f"Unsupported GNN mode {mode!r}")
        self.proto_dim = int(proto_dim)
        self.hidden_dim = int(hidden_dim)
        self.mode = mode

        # Node projections (Section IV-C1)
        self.hist_proj = nn.Linear(2 * proto_dim + 3, hidden_dim)
        self.target_proj = nn.Linear(2 * proto_dim + 5, hidden_dim)

        # Layer 1: Temporal domain (Eq. 8)
        self.W_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_pre = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_time = nn.Parameter(torch.zeros(hidden_dim))

        # Layer 2: Spatial domain (Eqs. 9-10)
        self.W_rel = nn.Linear(4, hidden_dim, bias=False)
        self.v_hist = nn.Parameter(torch.zeros(hidden_dim))
        self.v_anc = nn.Parameter(torch.zeros(hidden_dim))
        self.gamma = nn.Parameter(torch.zeros(()))

        # Layer 3: Class domain (Eq. 11)
        self.W_val = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cls_attn = nn.Linear(2 * hidden_dim, 1, bias=False)
        self.W_cls = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero readout initialization yields w_{A,c} = 0.5 and w_{jc} = 0.5 / k_c at t = 0."""
        nn.init.xavier_uniform_(self.hist_proj.weight)
        nn.init.zeros_(self.hist_proj.bias)
        nn.init.xavier_uniform_(self.target_proj.weight)
        nn.init.zeros_(self.target_proj.bias)
        nn.init.xavier_uniform_(self.W_self.weight)
        nn.init.xavier_uniform_(self.W_pre.weight)
        nn.init.zeros_(self.v_time)
        nn.init.xavier_uniform_(self.W_rel.weight)
        nn.init.zeros_(self.v_hist)
        nn.init.zeros_(self.v_anc)
        nn.init.zeros_(self.gamma)
        nn.init.xavier_uniform_(self.W_val.weight)
        nn.init.xavier_uniform_(self.cls_attn.weight)
        nn.init.zeros_(self.W_cls.weight)

    def _encode_target_class(
        self,
        summary: ClassSummary,
        cls: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        m0 = summary.prototypes.get(0, np.zeros(self.proto_dim, dtype=np.float32))
        mc = summary.prototypes.get(cls, np.zeros(self.proto_dim, dtype=np.float32))
        qc = np.asarray([float(summary.demand_scores[cls])], dtype=np.float32)
        raw = np.concatenate((m0, mc, qc, summary.detector_response_stats.astype(np.float32)), axis=0)
        return torch.tanh(self.target_proj(torch.as_tensor(raw, device=device, dtype=dtype)))

    def _encode_historical_nodes(
        self,
        entries: Sequence[PairedMemoryEntry],
        round_id: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        rows = []
        for e in entries:
            meta = np.asarray(
                [
                    math.log1p(max(0, e.e_nor)),
                    math.log1p(max(0, e.e_atk)),
                    math.log1p(max(0, int(round_id) - int(e.timestamp))),
                ],
                dtype=np.float32,
            )
            rows.append(np.concatenate((e.m_nor, e.m_atk, meta), axis=0))
        mat = torch.as_tensor(np.stack(rows, axis=0), device=device, dtype=dtype)
        return self.hist_proj(mat)

    def _temporal_propagation(
        self,
        h0: torch.Tensor,
        entries: Sequence[PairedMemoryEntry],
    ) -> torch.Tensor:
        """Eq. (8): directed temporal links k -> j connecting consecutive memories from same source and class."""
        if self.mode == "one_stage" or len(entries) <= 1:
            return h0
        by_source: Dict[str, List[int]] = {}
        for idx, e in enumerate(entries):
            by_source.setdefault(e.source_station, []).append(idx)

        deltas = [torch.zeros_like(h0[0]) for _ in range(len(entries))]
        for indices in by_source.values():
            ordered = sorted(indices, key=lambda idx: (entries[idx].timestamp, entries[idx].entry_id))
            for pos in range(1, len(ordered)):
                k_idx = ordered[pos - 1]
                j_idx = ordered[pos]
                gap = max(0, int(entries[j_idx].timestamp) - int(entries[k_idx].timestamp))
                if gap <= 0:
                    continue
                gap_term = self.v_time * math.log(1.0 + gap)
                msg = torch.tanh(self.W_self(h0[j_idx]) + self.W_pre(h0[k_idx]) + gap_term)
                deltas[j_idx] = deltas[j_idx] + msg
        return h0 + torch.stack(deltas, dim=0)

    def _score_sources(
        self,
        h_state: torch.Tensor,
        h1_hist: torch.Tensor,
        rel_mat: torch.Tensor,
        rho_align: float,
    ) -> torch.Tensor:
        """Eq. (9): compute score vector a_c(h) over B_c = {A} U H_c."""
        k_c = h1_hist.size(0)
        hist_scores = torch.tanh(h_state[None, :] + h1_hist + self.W_rel(rel_mat)) @ self.v_hist
        anc_score = self.v_anc.dot(h_state) + math.log(float(k_c)) + self.gamma * float(rho_align)
        return torch.cat((anc_score.reshape(1), hist_scores), dim=0)

    def forward_graph(
        self,
        cache: QueryGraphCache,
        kappa: float = 4.0,
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run GNN on G_i^t and return {c: (w_{A,c}, bar{d}_c, w_{hist,c})} for c in Q_i^t."""
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        summary = cache.summary
        observed = sorted(set(summary.observed_attacks) | set(summary.eligible_queries))
        if not observed:
            return {}

        m0_target = summary.prototypes.get(0, np.zeros(self.proto_dim, dtype=np.float32))
        rep_all = [arr for arr in summary.rep_event_embeddings.values() if len(arr) > 0]
        rep_concat = np.concatenate(rep_all, axis=0) if rep_all else np.empty((0, self.proto_dim), dtype=np.float32)

        h_c_map: Dict[int, torch.Tensor] = {}
        z_c_list: List[torch.Tensor] = []
        hist_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for c in observed:
            hc = self._encode_target_class(summary, c, device, dtype)
            h_c_map[c] = hc
            entries = cache.retrieved_by_class.get(c, [])
            if c in summary.eligible_queries and len(entries) > 0:
                h0 = self._encode_historical_nodes(entries, cache.round_id, device, dtype)
                h1 = self._temporal_propagation(h0, entries)
                mc_target = summary.prototypes.get(c, np.zeros(self.proto_dim, dtype=np.float32))
                rels = np.stack(
                    [compute_relation_vector(e, mc_target, m0_target, rep_concat) for e in entries],
                    axis=0,
                )
                rel_t = torch.as_tensor(rels, device=device, dtype=dtype)
                dirs_t = torch.as_tensor(np.stack([e.direction for e in entries], axis=0), device=device, dtype=dtype)
                scores_init = self._score_sources(hc, h1, rel_t, summary.encoder_alignment)
                alpha_c = F.softmax(scores_init, dim=0)
                zc = hc + (alpha_c[1:, None] * h1).sum(dim=0)
                hist_cache[c] = (h1, rel_t, dirs_t)
            else:
                # For c in V_i^t \ Q_i^t or k_c = 0, z_c = h_c (Section IV-C2b)
                zc = hc
            z_c_list.append(zc)

        # Layer 3: Class-domain coordination (Eq. 11)
        if self.mode == "full" and len(observed) > 0:
            Z = torch.stack(z_c_list, dim=0)
            Z_val = self.W_val(Z)
            n_v = Z_val.size(0)
            left = Z_val[:, None, :].expand(n_v, n_v, self.hidden_dim)
            right = Z_val[None, :, :].expand(n_v, n_v, self.hidden_dim)
            pair_feat = torch.cat((left, right), dim=-1)
            e_scores = F.leaky_relu(self.cls_attn(pair_feat).squeeze(-1), negative_slope=0.2)
            beta = F.softmax(e_scores, dim=1)
            refined_all = torch.stack([h_c_map[c] for c in observed], dim=0) + self.W_cls(beta @ Z_val)
            h_tilde_map = {c: refined_all[idx] for idx, c in enumerate(observed)}
        else:
            h_tilde_map = h_c_map

        outputs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for c in summary.eligible_queries:
            if c not in hist_cache:
                w_anc = torch.ones((), device=device, dtype=dtype)
                d_bar = torch.zeros(self.proto_dim, device=device, dtype=dtype)
                w_hist = torch.zeros(0, device=device, dtype=dtype)
            else:
                h1, rel_t, dirs_t = hist_cache[c]
                final_scores = self._score_sources(h_tilde_map[c], h1, rel_t, summary.encoder_alignment)
                w_c = F.softmax(final_scores, dim=0)
                w_anc = w_c[0]
                w_hist = w_c[1:]
                d_bar = float(kappa) * (w_hist @ dirs_t)
            outputs[c] = (w_anc, d_bar, w_hist)
        return outputs
