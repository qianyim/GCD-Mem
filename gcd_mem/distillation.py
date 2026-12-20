"""Personalized Teacher Construction, Feedback-Driven Optimization, and Distillation (Section IV-D).

Implements:
  - Personalized teacher logit margins and reconstructed distribution p_T(x) in Eq. (12)
  - Event-level class-balanced teacher objective and Anchor KL term in Eq. (13)
  - Exact (d + 1)-scalar feedback derivatives (g_c^w, g_c^d) per queried class in Eq. (14)
  - Personalized knowledge distillation objective L_{S,i} in Eq. (15)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import WindowSplit, representative_event_windows


@dataclass
class TeacherGuidancePackage:
    """Guidance packet P_i^t = {(w_{A,c}, bar{d}_c)}_{c in Q_i^t} sent from edge server b to station i."""
    station_id: str
    round_id: int
    gnn_version: int
    queried_classes: List[int]              # Q_i^t
    w_anchor: Dict[int, float]              # w_{A,c} for c in Q_i^t
    d_fused: Dict[int, np.ndarray]          # bar{d}_c in R^d for c in Q_i^t
    demand_scores: np.ndarray               # q_y for y in {0..5}


@dataclass
class TeacherFeedbackPacket:
    """Feedback packet F_i^t = {(g_c^w, g_c^d)}_{c in Q_i^t} returned by station i."""
    station_id: str
    round_id: int
    gnn_version: int
    grad_w: Dict[int, float]                # g_c^w scalar per queried class
    grad_d: Dict[int, np.ndarray]           # g_c^d in R^d per queried class
    teacher_loss: float

    @property
    def num_scalars(self) -> int:
        return sum(1 + len(vec) for vec in self.grad_d.values())


def construct_teacher_logits(
    anchor_logits: torch.Tensor,
    ref_embeddings: torch.Tensor,
    queried_classes: List[int],
    w_anc_tensors: Mapping[int, torch.Tensor],
    d_bar_tensors: Mapping[int, torch.Tensor],
) -> torch.Tensor:
    """Eq. (12): Delta_{T,c}(x) = w_{A,c} Delta_{A,c}(x) + e(x)^T bar{d}_c for c in Q_i^t."""
    normal_logit = anchor_logits[:, 0:1]
    cols = [normal_logit]
    q_set = set(queried_classes)
    for c in range(1, 6):
        if c in q_set:
            delta_a = anchor_logits[:, c : c + 1] - normal_logit
            hist_term = (ref_embeddings @ d_bar_tensors[c])[:, None]
            delta_t = w_anc_tensors[c] * delta_a + hist_term
            cols.append(normal_logit + delta_t)
        else:
            cols.append(anchor_logits[:, c : c + 1])
    return torch.cat(cols, dim=1)


def _event_mean_probs(probs: torch.Tensor, inv: torch.Tensor, num_events: int) -> torch.Tensor:
    """Average window probabilities within each event nu: bar{p}(nu) = (1/|nu|) sum_{x in nu} p(x)."""
    counts = torch.bincount(inv, minlength=num_events).to(dtype=probs.dtype).clamp_min(1.0)
    summed = torch.zeros((num_events, probs.size(1)), device=probs.device, dtype=probs.dtype)
    summed.index_add_(0, inv, probs)
    return summed / counts[:, None]


def class_balanced_event_nll(
    window_probs: torch.Tensor,
    event_labels: torch.Tensor,
    inv: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """E^{cb}[-log bar{p}_{y_nu}(nu)]: average events within each observed class, weight observed classes equally."""
    num_events = len(event_labels)
    if num_events == 0:
        return window_probs.sum() * 0.0
    ev_probs = _event_mean_probs(window_probs, inv, num_events)
    idx = torch.arange(num_events, device=window_probs.device)
    ev_nll = -torch.log(ev_probs[idx, event_labels].clamp_min(eps))

    observed_classes = torch.unique(event_labels)
    cls_terms = [ev_nll[event_labels == c].mean() for c in observed_classes]
    return torch.stack(cls_terms).mean()


def compute_teacher_feedback(
    package: TeacherGuidancePackage,
    anchor_logits_fb: torch.Tensor,
    ref_emb_fb: torch.Tensor,
    fb_split: WindowSplit,
) -> Optional[TeacherFeedbackPacket]:
    """Evaluate personalized teacher on D_{i,fb}^t (Eq. 13) and compute exact derivatives (Eq. 14)."""
    if fb_split.empty or not package.queried_classes:
        return None
    device, dtype = anchor_logits_fb.device, anchor_logits_fb.dtype
    _, ev_labels_np, inv_np = representative_event_windows(fb_split)
    if len(ev_labels_np) == 0:
        return None

    ev_labels = torch.as_tensor(ev_labels_np, device=device, dtype=torch.long)
    inv = torch.as_tensor(inv_np, device=device, dtype=torch.long)

    w_vars: Dict[int, torch.Tensor] = {}
    d_vars: Dict[int, torch.Tensor] = {}
    for c in package.queried_classes:
        w_vars[c] = torch.tensor(float(package.w_anchor[c]), device=device, dtype=dtype, requires_grad=True)
        d_vars[c] = torch.tensor(package.d_fused[c], device=device, dtype=dtype, requires_grad=True)

    teacher_logits = construct_teacher_logits(
        anchor_logits_fb.detach(),
        ref_emb_fb.detach(),
        package.queried_classes,
        w_vars,
        d_vars,
    )
    p_teacher = F.softmax(teacher_logits, dim=1)
    p_anchor = F.softmax(anchor_logits_fb.detach(), dim=1)

    # First term of Eq. (13): E^{cb}_{D_{i,fb}^t} [-log bar{p}_{T, y_nu}(nu)]
    loss_cb = class_balanced_event_nll(p_teacher, ev_labels, inv)

    # Second term of Eq. (13): L_anc = mean D_KL(p_A(x) || p_T(x)) over Anchor-correct feedback events
    ev_anchor_probs = _event_mean_probs(p_anchor, inv, len(ev_labels))
    anchor_correct_ev = ev_anchor_probs.argmax(dim=1) == ev_labels
    anchor_correct_win = anchor_correct_ev[inv]
    if bool(anchor_correct_win.any()):
        kl_win = F.kl_div(
            F.log_softmax(teacher_logits[anchor_correct_win], dim=1),
            p_anchor[anchor_correct_win],
            reduction="batchmean",
        )
    else:
        kl_win = loss_cb * 0.0

    total_loss = loss_cb + kl_win
    params = [w_vars[c] for c in package.queried_classes] + [d_vars[c] for c in package.queried_classes]
    grads = torch.autograd.grad(total_loss, params)
    q_len = len(package.queried_classes)
    gw_map = {c: float(grads[idx].detach().cpu().item()) for idx, c in enumerate(package.queried_classes)}
    gd_map = {
        c: grads[q_len + idx].detach().cpu().numpy().astype(np.float32)
        for idx, c in enumerate(package.queried_classes)
    }
    return TeacherFeedbackPacket(
        station_id=package.station_id,
        round_id=package.round_id,
        gnn_version=package.gnn_version,
        grad_w=gw_map,
        grad_d=gd_map,
        teacher_loss=float(total_loss.detach().cpu().item()),
    )


def fit_anchor_head(
    head_template: nn.Module,
    init_head_state: Mapping[str, torch.Tensor],
    z_train: torch.Tensor,
    train_split: WindowSplit,
    lr: float = 0.05,
    steps: int = 12,
) -> Dict[str, torch.Tensor]:
    """Adapt private head on D_i^t with frozen theta_G^t to form the local Anchor (Algorithm 1, line 21)."""
    head = copy.deepcopy(head_template).to(z_train.device)
    head.load_state_dict(init_head_state)
    if train_split.empty or len(z_train) == 0:
        return {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    _, ev_labels_np, inv_np = representative_event_windows(train_split)
    ev_labels = torch.as_tensor(ev_labels_np, device=z_train.device, dtype=torch.long)
    inv = torch.as_tensor(inv_np, device=z_train.device, dtype=torch.long)

    head.train()
    opt = torch.optim.SGD(head.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        probs = F.softmax(head(z_train), dim=1)
        loss = class_balanced_event_nll(probs, ev_labels, inv)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}


def distill_student_head(
    head_template: nn.Module,
    anchor_head_state: Mapping[str, torch.Tensor],
    z_tr: torch.Tensor,
    tr_split: WindowSplit,
    teacher_logits_tr: torch.Tensor,
    z_fb: torch.Tensor,
    fb_split: WindowSplit,
    teacher_logits_fb: torch.Tensor,
    package: TeacherGuidancePackage,
    kd_filtering: bool = True,
    lr: float = 0.05,
    steps: int = 15,
) -> Dict[str, torch.Tensor]:
    """Personalized Knowledge Distillation in Eq. (15) (Algorithm 1, line 24).

    When `kd_filtering=False` ('Unfiltered KD' in Section VI-C),
    teacher-correctness filtering (chi_nu) and certainty weighting (omega_fb) are disabled.
    """
    device = z_tr.device
    student = copy.deepcopy(head_template).to(device)
    student.load_state_dict(anchor_head_state)
    if not package.queried_classes or (tr_split.empty and fb_split.empty):
        return copy.deepcopy(dict(anchor_head_state))

    p_teacher_tr = F.softmax(teacher_logits_tr.detach(), dim=1) if len(z_tr) > 0 else None
    p_teacher_fb = F.softmax(teacher_logits_fb.detach(), dim=1) if len(z_fb) > 0 else None

    has_tr = not tr_split.empty and len(z_tr) > 0
    if has_tr:
        _, ev_labels_np, inv_tr_np = representative_event_windows(tr_split)
        ev_labels_tr = torch.as_tensor(ev_labels_np, device=device, dtype=torch.long)
        inv_tr = torch.as_tensor(inv_tr_np, device=device, dtype=torch.long)
        ev_t_probs = _event_mean_probs(p_teacher_tr, inv_tr, len(ev_labels_tr))
        allowed_cls = {0} | set(package.queried_classes)
        allowed_mask = torch.tensor([int(y) in allowed_cls for y in ev_labels_np], device=device, dtype=torch.bool)
        if kd_filtering:
            chi = ((ev_t_probs.argmax(dim=1) == ev_labels_tr) & allowed_mask).to(dtype=z_tr.dtype)
        else:
            chi = torch.ones(len(ev_labels_tr), device=device, dtype=z_tr.dtype)
        q_vec = torch.as_tensor(package.demand_scores, device=device, dtype=z_tr.dtype)[ev_labels_tr]
        q_chi = q_vec * chi

    has_fb = not fb_split.empty and len(z_fb) > 0
    if has_fb:
        if kd_filtering:
            ent = -(p_teacher_fb * torch.log(p_teacher_fb.clamp_min(1e-12))).sum(dim=1)
            omega_fb = (1.0 - ent / math.log(6.0)).clamp(0.0, 1.0)
        else:
            omega_fb = torch.ones(len(z_fb), device=device, dtype=z_fb.dtype)

    student.train()
    opt = torch.optim.SGD(student.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device, dtype=z_tr.dtype)

        if has_tr:
            logits_s_tr = student(z_tr)
            p_s_tr = F.softmax(logits_s_tr, dim=1)
            loss = loss + class_balanced_event_nll(p_s_tr, ev_labels_tr, inv_tr)

            if float(q_chi.sum().item()) > 1e-8:
                kl_win_tr = F.kl_div(F.log_softmax(logits_s_tr, dim=1), p_teacher_tr, reduction="none").sum(dim=1)
                ev_counts = torch.bincount(inv_tr, minlength=len(ev_labels_tr)).to(dtype=z_tr.dtype).clamp_min(1.0)
                ev_kl = torch.zeros(len(ev_labels_tr), device=device, dtype=z_tr.dtype)
                ev_kl.index_add_(0, inv_tr, kl_win_tr)
                ev_kl = ev_kl / ev_counts

                obs_cls = torch.unique(ev_labels_tr)
                num_terms = [((q_chi * ev_kl)[ev_labels_tr == c]).mean() for c in obs_cls]
                den_terms = [(q_chi[ev_labels_tr == c]).mean() for c in obs_cls]
                num_cb = torch.stack(num_terms).mean()
                den_cb = torch.stack(den_terms).mean()
                if float(den_cb.item()) > 1e-8:
                    loss = loss + num_cb / den_cb

        if has_fb and float(omega_fb.sum().item()) > 1e-8:
            logits_s_fb = student(z_fb)
            kl_win_fb = F.kl_div(F.log_softmax(logits_s_fb, dim=1), p_teacher_fb, reduction="none").sum(dim=1)
            loss = loss + (omega_fb * kl_win_fb).sum() / omega_fb.sum()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()

    return {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
