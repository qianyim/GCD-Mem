"""Hierarchical Federated Training Workflow for GCD-Mem (Section IV-A, Algorithm 1).

Supports the full GCD-Mem model and all seven ablation variants in Table IV (Section VI-C):
  - 'full':                 Full GCD-Mem (paired memory + 3-layer GNN + personalized distillation)
  - 'two_stage':            Two-stage GNN (Temporal + Spatial layers, omitting Class layer)
  - 'one_stage':            One-stage GNN (Spatial attention on current-period paired memories)
  - 'fixed_weights':        Frozen GNN with 0.5 on local Anchor and uniform weights on retrieved sources
  - 'attack_only_memory':   Stores attack prototypes anchored only to Day-1 warm-up normal mean
  - 'shuffled_pairing':     Permutes concurrent normal-traffic prototypes across peer slots on retrieval
  - 'unfiltered_kd':        Unconditional distillation without correctness filtering or certainty weighting
  - 'without_memory':       Local Anchor head adaptation on shared encoder without edge memory
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .data import (
    ADSBFederatedStream,
    WindowSplit,
    distinct_event_counts,
    representative_event_windows,
)
from .distillation import (
    TeacherFeedbackPacket,
    TeacherGuidancePackage,
    compute_teacher_feedback,
    construct_teacher_logits,
    distill_student_head,
    fit_anchor_head,
)
from .gnn import ClassSummary, EdgeKnowledgeGNN, QueryGraphCache, compute_demand_score
from .memory import (
    PairedMemoryBank,
    PairedMemoryEntry,
    compute_class_prototypes,
    compute_reference_embeddings,
    unit_np,
)
from .metrics import (
    TeacherDiagnosticsTracker,
    binary_security_metrics,
    cumulative_macro_f1,
    macro_f1_from_cm,
    per_class_f1_from_cm,
    rolling_window_macro_f1,
    rounds_to_targets,
)
from .models import (
    Detector,
    EMBED_DIM,
    clone_state,
    encoder_update_cosine,
    freeze_reference_encoder,
    hierarchical_aggregate,
    run_shared_warmup,
    stable_station_seed,
)

ABLATION_VARIANTS = (
    "full",
    "two_stage",
    "one_stage",
    "fixed_weights",
    "attack_only_memory",
    "shuffled_pairing",
    "unfiltered_kd",
    "without_memory",
)


@dataclass
class GCDMemConfig:
    """Hyperparameters matching Section VI-A3."""
    backbone: str = "lstm"
    variant: str = "full"
    seed: int = 42
    memory_slots: int = 3          # n = 3
    kappa: float = 4.0             # kappa = 4
    tau_sim: float = 0.95          # tau_sim = 0.95
    gnn_hidden: int = 16           # d_h = 16
    gnn_lr: float = 0.01           # Adam lr = 0.01
    local_lr: float = 0.2          # SGD lr = 0.2
    local_epochs: int = 3          # 3 local epochs
    batch_size: int = 256          # batch size 256
    feedback_window_rounds: int = 8  # 48-h rolling feedback pool (8 six-hour rounds)
    min_query_train_events: int = 1
    min_query_fb_events: int = 1
    max_rounds: Optional[int] = None
    device: str = "cpu"


class EdgeCoordinatorState:
    """Regional edge server b maintaining paired memory bank M_b and shared GNN psi_b."""

    def __init__(self, edge_id: str, members: List[str], cfg: GCDMemConfig, device: torch.device):
        self.edge_id = edge_id
        self.members = list(members)
        self.cfg = cfg
        self.device = device

        self.memory = PairedMemoryBank(capacity=cfg.memory_slots, tau_sim=cfg.tau_sim)

        gnn_mode = {
            "full": "full",
            "attack_only_memory": "full",
            "shuffled_pairing": "full",
            "unfiltered_kd": "full",
            "two_stage": "two_stage",
            "one_stage": "one_stage",
            "fixed_weights": "fixed_weights",
            "without_memory": "fixed_weights",
        }[cfg.variant]
        torch.manual_seed(cfg.seed + int(edge_id[1:]) * 131)
        self.gnn = EdgeKnowledgeGNN(proto_dim=EMBED_DIM, hidden_dim=cfg.gnn_hidden, mode=gnn_mode).to(device)
        self.optimizer = torch.optim.Adam(self.gnn.parameters(), lr=cfg.gnn_lr, betas=(0.9, 0.999))
        self.gnn_version = 0
        self.cached_graphs: Dict[str, QueryGraphCache] = {}

    def apply_feedback_surrogate(self, feedbacks: List[TeacherFeedbackPacket]) -> Optional[float]:
        """Replay cached graphs at issuing GNN parameters and backpropagate Eq. (14) derivatives."""
        if self.cfg.variant in ("fixed_weights", "without_memory") or not feedbacks:
            return None
        valid = [
            fb for fb in feedbacks
            if fb.station_id in self.cached_graphs
            and fb.gnn_version == self.gnn_version
            and len(fb.grad_w) > 0
        ]
        if not valid:
            return None

        self.optimizer.zero_grad(set_to_none=True)
        surrogate_terms = []
        for fb in valid:
            cache = self.cached_graphs[fb.station_id]
            out = self.gnn.forward_graph(cache, kappa=self.cfg.kappa)
            client_term = torch.zeros((), device=self.device)
            for c, gw in fb.grad_w.items():
                if c not in out:
                    continue
                w_anc, d_bar, _ = out[c]
                gd_t = torch.as_tensor(fb.grad_d[c], device=self.device, dtype=d_bar.dtype)
                client_term = client_term + float(gw) * w_anc + gd_t.dot(d_bar)
            surrogate_terms.append(client_term)

        if not surrogate_terms:
            return None
        surrogate = torch.stack(surrogate_terms).mean()
        if surrogate.requires_grad:
            surrogate.backward()
            torch.nn.utils.clip_grad_norm_(self.gnn.parameters(), 5.0)
            self.optimizer.step()
            self.gnn_version += 1
        return float(np.mean([fb.teacher_loss for fb in valid]))


class GCDMemFederatedTrainer:
    """Executes the hierarchical station-edge-cloud GCD-Mem training process (Algorithm 1)."""

    def __init__(self, stream: ADSBFederatedStream, cfg: GCDMemConfig):
        if cfg.variant not in ABLATION_VARIANTS:
            raise ValueError(f"Unknown variant {cfg.variant!r}; expected one of {ABLATION_VARIANTS}")
        self.stream = stream
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.model = Detector(backbone=cfg.backbone, embed_dim=EMBED_DIM).to(self.device)

        self.global_encoder = self.model.encoder_state()
        self.private_heads: Dict[str, Dict[str, torch.Tensor]] = {
            cid: self.model.head_state() for cid in stream.clients
        }
        self.prev_prototypes: Dict[Tuple[str, int], np.ndarray] = {}
        self.pending_feedback: Dict[str, TeacherFeedbackPacket] = {}

        self.edges: Dict[str, EdgeCoordinatorState] = {
            eid: EdgeCoordinatorState(eid, members, cfg, self.device)
            for eid, members in stream.edges.items()
        }
        self.ref_encoder = None
        self.warmup_normal_mean: np.ndarray = np.zeros(EMBED_DIM, dtype=np.float32)

    def _local_train_step(
        self,
        cid: str,
        train_split: WindowSplit,
        round_id: int,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Train local encoder theta_i^t and head on D_i^t (Algorithm 1, line 3)."""
        self.model.load_parts(self.global_encoder, self.private_heads[cid])
        if train_split.empty:
            return self.model.encoder_state(), self.model.head_state()

        X_t = torch.as_tensor(train_split.X, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(train_split.y, dtype=torch.long, device=self.device)

        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=self.cfg.local_lr)
        rng = np.random.default_rng(stable_station_seed(self.cfg.seed, round_id, cid))
        for _ in range(self.cfg.local_epochs):
            perm = rng.permutation(len(train_split))
            for s in range(0, len(perm), self.cfg.batch_size):
                ix = perm[s : s + self.cfg.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.model(X_t[ix]), y_t[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        return self.model.encoder_state(), self.model.head_state()

    @torch.no_grad()
    def _encode_windows(self, enc_state: Dict[str, torch.Tensor], X: np.ndarray) -> torch.Tensor:
        if len(X) == 0:
            return torch.empty((0, EMBED_DIM), dtype=torch.float32, device=self.device)
        self.model.encoder.load_state_dict(enc_state)
        self.model.encoder.eval()
        chunks = []
        for s in range(0, len(X), self.cfg.batch_size):
            xb = torch.as_tensor(X[s : s + self.cfg.batch_size], dtype=torch.float32, device=self.device)
            chunks.append(self.model.encoder(xb).detach())
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _detector_response_stats(self, cid: str, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(4, dtype=np.float32)
        self.model.load_parts(self.global_encoder, self.private_heads[cid])
        self.model.eval()
        probs_list = []
        for s in range(0, len(X), self.cfg.batch_size):
            xb = torch.as_tensor(X[s : s + self.cfg.batch_size], dtype=torch.float32, device=self.device)
            probs_list.append(F.softmax(self.model(xb), dim=1).cpu().numpy())
        probs = np.concatenate(probs_list, axis=0)
        max_conf = float(probs.max(axis=1).mean())
        normal_mass = float(probs[:, 0].mean())
        atk_mass = float(1.0 - normal_mass)
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1).mean() / math.log(6.0))
        return np.asarray([max_conf, normal_mass, atk_mass, ent], dtype=np.float32)

    @torch.no_grad()
    def _evaluate_round(self, round_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Independent window-level test inference without requiring event boundaries (Sections IV-D3 & VI-A3)."""
        cm_round = np.zeros((6, 6), dtype=np.int64)
        ys_all, preds_all, scores_all = [], [], []
        self.model.encoder.load_state_dict(self.global_encoder)
        self.model.eval()
        for cid in self.stream.clients:
            _, _, test_split = self.stream.get_round_splits(cid, round_id)
            if test_split.empty:
                continue
            self.model.head.load_state_dict(self.private_heads[cid])
            probs_list = []
            for s in range(0, len(test_split), self.cfg.batch_size):
                xb = torch.as_tensor(test_split.X[s : s + self.cfg.batch_size], dtype=torch.float32, device=self.device)
                probs_list.append(F.softmax(self.model(xb), dim=1).cpu().numpy())
            win_probs = np.concatenate(probs_list, axis=0)
            win_preds = win_probs.argmax(axis=1)
            atk_scores = 1.0 - win_probs[:, 0]

            cm_round += np.bincount(test_split.y * 6 + win_preds, minlength=36).reshape(6, 6)
            ys_all.append(test_split.y)
            preds_all.append(win_preds)
            scores_all.append(atk_scores.astype(np.float32))

        if not ys_all:
            empty_i = np.empty(0, dtype=np.int64)
            return cm_round, empty_i, empty_i, np.empty(0, dtype=np.float32)
        return (
            cm_round,
            np.concatenate(ys_all, axis=0),
            np.concatenate(preds_all, axis=0),
            np.concatenate(scores_all, axis=0),
        )

    def _permute_retrieved_normals(
        self,
        entries: List[PairedMemoryEntry],
        cid: str,
        cls: int,
        round_id: int,
    ) -> List[PairedMemoryEntry]:
        """Shuffled pairing ablation: permute concurrent normal prototypes across peer slots on retrieval."""
        if len(entries) <= 1:
            return entries
        rng = np.random.default_rng(stable_station_seed(self.cfg.seed, round_id, f"{cid}|c{cls}", salt=1301))
        n_entries = len(entries)
        perm = rng.permutation(n_entries)
        if np.all(perm == np.arange(n_entries)):
            perm = np.roll(perm, 1)
        shuffled: List[PairedMemoryEntry] = []
        for idx, e in enumerate(entries):
            e_copy = copy.deepcopy(e)
            donor = entries[int(perm[idx])]
            e_copy.m_nor = donor.m_nor.copy()
            e_copy.e_nor = donor.e_nor
            shuffled.append(e_copy)
        return shuffled

    def warmup(self) -> None:
        """Shared Day-1 federated warm-up initializing theta_G^0, {phi_i}, and frozen f_ref."""
        warm_state = run_shared_warmup(
            model=self.model,
            stream=self.stream,
            seed=self.cfg.seed,
            lr=self.cfg.local_lr,
            local_epochs=self.cfg.local_epochs,
            batch_size=self.cfg.batch_size,
            device=self.device,
        )
        self.model.load_state_dict(warm_state)
        self.global_encoder = self.model.encoder_state()
        init_head = self.model.head_state()
        self.private_heads = {cid: clone_state(init_head) for cid in self.stream.clients}
        self.ref_encoder = freeze_reference_encoder(self.model.encoder, self.global_encoder, self.device)

        # Compute Day-1 warm-up normal mean in f_ref for the Attack-only memory ablation
        nor_vecs = []
        for r in range(self.stream.warmup_rounds):
            for cid in self.stream.clients:
                tr, _, _ = self.stream.get_round_splits(cid, r)
                if tr.empty or not np.any(tr.y == 0):
                    continue
                e_nor = compute_reference_embeddings(self.ref_encoder, tr.X[tr.y == 0], self.device, self.cfg.batch_size)
                nor_vecs.append(e_nor.sum(axis=0))
        if nor_vecs:
            self.warmup_normal_mean = unit_np(np.sum(nor_vecs, axis=0))
        else:
            self.warmup_normal_mean = unit_np(np.ones(EMBED_DIM, dtype=np.float32))

    def run(self) -> Dict[str, object]:
        """Execute warm-up followed by online evaluation and federated adaptation rounds t = 4..T-1."""
        self.warmup()
        end_round = self.cfg.max_rounds if self.cfg.max_rounds is not None else self.stream.num_rounds

        round_cms: Dict[int, np.ndarray] = {}
        total_cm = np.zeros((6, 6), dtype=np.int64)
        all_y, all_pred, all_score = [], [], []
        teacher_diag = TeacherDiagnosticsTracker()

        # First-recurrence recall tracking on altitude (2) and velocity (3) (Section VI-D)
        seen_modes: Dict[Tuple[str, int], set] = {}
        last_mode: Dict[Tuple[str, int], int] = {}
        active_recurrence: Dict[Tuple[str, int], Optional[int]] = {}
        recurrence_hits = 0
        recurrence_total = 0

        for t in range(self.stream.warmup_rounds, end_round):
            # 0. Prequential evaluation on arriving round-t test windows
            cm_t, y_t_eval, p_t_eval, s_t_eval = self._evaluate_round(t)
            round_cms[t] = cm_t
            total_cm += cm_t
            if len(y_t_eval) > 0:
                all_y.append(y_t_eval)
                all_pred.append(p_t_eval)
                all_score.append(s_t_eval)

            # Update mode recurrence episode state per station and recurring class
            for cid in self.stream.clients:
                tr_chk, _, te_chk = self.stream.get_round_splits(cid, t)
                for cls in (2, 3):
                    cur_m = -1
                    if not te_chk.empty and te_chk.mode_id is not None and np.any((te_chk.y == cls) & (te_chk.mode_id >= 0)):
                        cur_m = int(te_chk.mode_id[(te_chk.y == cls) & (te_chk.mode_id >= 0)][0])
                    elif not tr_chk.empty and tr_chk.mode_id is not None and np.any((tr_chk.y == cls) & (tr_chk.mode_id >= 0)):
                        cur_m = int(tr_chk.mode_id[(tr_chk.y == cls) & (tr_chk.mode_id >= 0)][0])
                    if cur_m < 0:
                        continue
                    key_mc = (cid, cls)
                    hist_m = seen_modes.setdefault(key_mc, set())
                    prev_m = last_mode.get(key_mc, -1)
                    if cur_m != prev_m:
                        active_recurrence[key_mc] = cur_m if cur_m in hist_m else None
                        hist_m.add(cur_m)
                        last_mode[key_mc] = cur_m

            # 1. Local encoder training & class summary S_i^t construction (Algorithm 1, lines 2-5)
            prev_global = clone_state(self.global_encoder)
            enc_uploads: Dict[str, Dict[str, torch.Tensor]] = {}
            sample_counts: Dict[str, int] = {}
            tr_splits: Dict[str, WindowSplit] = {}
            fb_splits: Dict[str, WindowSplit] = {}
            ref_tr_embs: Dict[str, np.ndarray] = {}
            summaries_raw: Dict[
                str,
                Tuple[
                    Dict[int, np.ndarray],
                    np.ndarray,
                    np.ndarray,
                    Dict[int, np.ndarray],
                    np.ndarray,
                    List[int],
                    List[int],
                ],
            ] = {}

            for cid in self.stream.clients:
                tr, fb = self.stream.get_round_training_and_feedback(
                    cid, t, feedback_window_rounds=self.cfg.feedback_window_rounds
                )
                tr_splits[cid] = tr
                fb_splits[cid] = fb
                if tr.empty:
                    continue

                resp_stats = self._detector_response_stats(cid, tr.X)
                local_enc, local_head = self._local_train_step(cid, tr, t)
                enc_uploads[cid] = local_enc
                self.private_heads[cid] = local_head
                sample_counts[cid] = len(tr)

                e_tr = compute_reference_embeddings(self.ref_encoder, tr.X, self.device, self.cfg.batch_size)
                ref_tr_embs[cid] = e_tr
                protos = compute_class_prototypes(e_tr, tr.y)
                if self.cfg.variant == "attack_only_memory" and 0 in protos:
                    protos[0] = self.warmup_normal_mean.copy()

                ev_cnt_tr = distinct_event_counts(tr)
                ev_cnt_fb = distinct_event_counts(fb)

                demands = np.zeros(6, dtype=np.float32)
                for y_cls in range(6):
                    demands[y_cls] = compute_demand_score(
                        int(ev_cnt_tr[y_cls]),
                        protos.get(y_cls),
                        self.prev_prototypes.get((cid, y_cls)),
                    )
                    if y_cls in protos:
                        self.prev_prototypes[(cid, y_cls)] = protos[y_cls].copy()

                # Up to 16 representative training-event unit embeddings per observed class (Section IV-C1)
                _, ev_y, inv = representative_event_windows(tr)
                rep_ev_by_cls: Dict[int, np.ndarray] = {}
                for y_cls in range(6):
                    ev_ids_y = np.flatnonzero(ev_y == y_cls)
                    if len(ev_ids_y) == 0:
                        continue
                    rows = [unit_np(e_tr[inv == k].mean(axis=0)) for k in ev_ids_y[:16]]
                    rep_ev_by_cls[y_cls] = np.stack(rows, axis=0)

                eligible = [
                    c for c in range(1, 6)
                    if c in protos
                    and 0 in protos
                    and ev_cnt_tr[0] >= 1
                    and ev_cnt_tr[c] >= self.cfg.min_query_train_events
                    and ev_cnt_fb[c] >= self.cfg.min_query_fb_events
                ]
                observed_atk = [c for c in range(1, 6) if ev_cnt_tr[c] >= 1 and c in protos]
                summaries_raw[cid] = (protos, ev_cnt_tr, demands, rep_ev_by_cls, resp_stats, eligible, observed_atk)

            if not enc_uploads:
                continue

            # 2. Edge feedback update & hierarchical encoder aggregation (Algorithm 1, lines 6-10)
            for eid, edge_state in self.edges.items():
                edge_fbs = [self.pending_feedback.pop(cid) for cid in edge_state.members if cid in self.pending_feedback]
                edge_state.apply_feedback_surrogate(edge_fbs)

            _, self.global_encoder = hierarchical_aggregate(enc_uploads, sample_counts, self.stream.edges)

            if self.cfg.variant == "without_memory":
                for cid in enc_uploads:
                    tr = tr_splits[cid]
                    z_tr = self._encode_windows(self.global_encoder, tr.X)
                    self.private_heads[cid] = fit_anchor_head(
                        self.model.head, self.private_heads[cid], z_tr, tr
                    )
                continue

            # 3. GNN source selection BEFORE writing round-t memories (Algorithm 1, lines 11-14)
            packages: Dict[str, TeacherGuidancePackage] = {}
            for eid, edge_state in self.edges.items():
                edge_state.cached_graphs.clear()
                for cid in edge_state.members:
                    if cid not in summaries_raw:
                        continue
                    protos, ev_cnt_tr, demands, rep_ev_by_cls, resp_stats, eligible, observed_atk = summaries_raw[cid]
                    rho = encoder_update_cosine(enc_uploads[cid], self.global_encoder, prev_global)
                    summary = ClassSummary(
                        prototypes=protos,
                        event_counts=ev_cnt_tr,
                        demand_scores=demands,
                        rep_event_embeddings=rep_ev_by_cls,
                        detector_response_stats=resp_stats,
                        eligible_queries=eligible,
                        observed_attacks=observed_atk,
                        encoder_alignment=rho,
                    )
                    retrieved: Dict[int, List[PairedMemoryEntry]] = {}
                    for c in eligible:
                        cand = [
                            e for e in edge_state.memory.snapshot_for_target(cid, c, edge_state.members)
                            if (self.cfg.variant != "one_stage" or e.timestamp == t - 1)
                        ]
                        if self.cfg.variant == "shuffled_pairing":
                            cand = self._permute_retrieved_normals(cand, cid, c, t)
                        retrieved[c] = cand

                    cache = QueryGraphCache(
                        station_id=cid,
                        round_id=t,
                        gnn_version=edge_state.gnn_version,
                        summary=summary,
                        retrieved_by_class=retrieved,
                    )
                    edge_state.cached_graphs[cid] = cache
                    with torch.no_grad():
                        gnn_out = edge_state.gnn.forward_graph(cache, kappa=self.cfg.kappa)
                    packages[cid] = TeacherGuidancePackage(
                        station_id=cid,
                        round_id=t,
                        gnn_version=edge_state.gnn_version,
                        queried_classes=eligible,
                        w_anchor={c: float(gnn_out[c][0].cpu().item()) for c in eligible},
                        d_fused={c: gnn_out[c][1].cpu().numpy().astype(np.float32) for c in eligible},
                        demand_scores=demands,
                    )

            # 4. Paired memory update with round-t pairs (Algorithm 1, lines 15-19)
            for eid, edge_state in self.edges.items():
                for cid in edge_state.members:
                    if cid not in summaries_raw:
                        continue
                    protos, ev_cnt_tr, *_ = summaries_raw[cid]
                    if 0 not in protos:
                        continue
                    tr = tr_splits[cid]
                    m_nor_store = (
                        self.warmup_normal_mean
                        if self.cfg.variant == "attack_only_memory"
                        else protos[0]
                    )
                    for c in range(1, 6):
                        if c in protos and ev_cnt_tr[c] > 0:
                            m_hint = -1
                            if tr.mode_id is not None and np.any(tr.y == c):
                                m_hint = int(tr.mode_id[tr.y == c][-1])
                            edge_state.memory.update_slot(
                                source_station=cid,
                                attack_class=c,
                                m_nor=m_nor_store,
                                m_atk=protos[c],
                                e_nor=int(ev_cnt_tr[0]),
                                e_atk=int(ev_cnt_tr[c]),
                                round_id=t,
                                mode_hint=m_hint,
                            )

            # 5. Local Anchor, Personalized Teacher, Feedback, & Distillation (Algorithm 1, lines 20-25)
            for cid, pkg in packages.items():
                tr = tr_splits[cid]
                fb = fb_splits[cid]
                z_tr = self._encode_windows(self.global_encoder, tr.X)
                anchor_state = fit_anchor_head(self.model.head, self.private_heads[cid], z_tr, tr)

                if not pkg.queried_classes:
                    self.private_heads[cid] = anchor_state
                    continue

                self.model.head.load_state_dict(anchor_state)
                self.model.head.eval()
                with torch.no_grad():
                    anc_logits_tr = self.model.head(z_tr)
                    e_tr_t = torch.as_tensor(ref_tr_embs[cid], dtype=torch.float32, device=self.device)
                    w_map = {c: torch.tensor(pkg.w_anchor[c], device=self.device) for c in pkg.queried_classes}
                    d_map = {c: torch.as_tensor(pkg.d_fused[c], device=self.device) for c in pkg.queried_classes}
                    t_logits_tr = construct_teacher_logits(anc_logits_tr, e_tr_t, pkg.queried_classes, w_map, d_map)

                if not fb.empty:
                    z_fb = self._encode_windows(self.global_encoder, fb.X)
                    e_fb_np = compute_reference_embeddings(self.ref_encoder, fb.X, self.device, self.cfg.batch_size)
                    e_fb_t = torch.as_tensor(e_fb_np, dtype=torch.float32, device=self.device)
                    with torch.no_grad():
                        anc_logits_fb = self.model.head(z_fb)
                        t_logits_fb = construct_teacher_logits(anc_logits_fb, e_fb_t, pkg.queried_classes, w_map, d_map)

                        _, ev_fb_y, inv_fb = representative_event_windows(fb)
                        p_fb = F.softmax(t_logits_fb, dim=1).cpu().numpy()
                        n_ev = len(ev_fb_y)
                        ev_p = np.zeros((n_ev, 6), dtype=np.float64)
                        np.add.at(ev_p, inv_fb, p_fb)
                        ev_p /= np.maximum(np.bincount(inv_fb, minlength=n_ev)[:, None], 1)
                        teacher_diag.update_round(ev_p, ev_fb_y)

                    fb_pkt = compute_teacher_feedback(pkg, anc_logits_fb, e_fb_t, fb)
                    if fb_pkt is not None:
                        self.pending_feedback[cid] = fb_pkt
                else:
                    z_fb = torch.empty((0, EMBED_DIM), device=self.device)
                    t_logits_fb = torch.empty((0, 6), device=self.device)

                kd_filtering = self.cfg.variant != "unfiltered_kd"
                self.private_heads[cid] = distill_student_head(
                    head_template=self.model.head,
                    anchor_head_state=anchor_state,
                    z_tr=z_tr,
                    tr_split=tr,
                    teacher_logits_tr=t_logits_tr,
                    z_fb=z_fb,
                    fb_split=fb,
                    teacher_logits_fb=t_logits_fb,
                    package=pkg,
                    kd_filtering=kd_filtering,
                )

                # Evaluate first-recurrence recall on the first round with eligible queries (Section VI-D)
                _, _, te_rec = self.stream.get_round_splits(cid, t)
                if not te_rec.empty and te_rec.mode_id is not None:
                    for cls in (2, 3):
                        key_mc = (cid, cls)
                        rec_m = active_recurrence.get(key_mc)
                        if rec_m is not None and cls in pkg.queried_classes:
                            m_cls = (te_rec.y == cls) & (te_rec.mode_id == rec_m)
                            if np.any(m_cls):
                                self.model.load_parts(self.global_encoder, self.private_heads[cid])
                                self.model.eval()
                                with torch.no_grad():
                                    xb = torch.as_tensor(te_rec.X[m_cls], dtype=torch.float32, device=self.device)
                                    preds = self.model(xb).argmax(dim=1).cpu().numpy()
                                recurrence_hits += int((preds == cls).sum())
                                recurrence_total += int(m_cls.sum())
                                active_recurrence[key_mc] = None

        max_proto_bytes = max(
            (edge.memory.total_prototype_scalars() * 4 for edge in self.edges.values()),
            default=0,
        )
        sec = (
            binary_security_metrics(
                np.concatenate(all_y, axis=0),
                np.concatenate(all_pred, axis=0),
                np.concatenate(all_score, axis=0),
            )
            if all_y
            else {"attack_recall": 0.0, "normal_fpr": 0.0, "recall_at_1pct_fpr": 0.0, "auroc": 0.0}
        )
        return {
            "method": f"GCD-Mem ({self.cfg.variant})",
            "backbone": self.cfg.backbone,
            "seed": self.cfg.seed,
            "macro_f1": macro_f1_from_cm(total_cm),
            "per_class_f1": per_class_f1_from_cm(total_cm).tolist(),
            "attack_recall": sec["attack_recall"],
            "normal_fpr": sec["normal_fpr"],
            "recall_at_1pct_fpr": sec["recall_at_1pct_fpr"],
            "auroc": sec["auroc"],
            "first_recurrence_recall": (
                (100.0 * recurrence_hits / recurrence_total) if recurrence_total > 0 else None
            ),
            "max_edge_prototype_kib": max_proto_bytes / 1024.0,
            "rolling8_curve": rolling_window_macro_f1(round_cms, window=8),
            "cumulative_curve": cumulative_macro_f1(round_cms),
            "rounds_to_target": rounds_to_targets(round_cms),
            "teacher_diagnostics": teacher_diag.summary(),
        }
