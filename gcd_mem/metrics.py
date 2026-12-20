"""Evaluation metrics, security trade-off metrics, rolling curves, and teacher diagnostics (Section VI)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


def per_class_f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """Compute six-class F1 (%) from a 6x6 confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    return 100.0 * f1


def macro_f1_from_cm(cm: np.ndarray, present_only: bool = False) -> float:
    """Six-class Macro-F1 (%) over all classes (or classes present in a trailing window)."""
    cm = np.asarray(cm, dtype=np.float64)
    f1 = per_class_f1_from_cm(cm)
    if present_only:
        present = cm.sum(axis=1) > 0
        return float(f1[present].mean()) if np.any(present) else 0.0
    return float(f1.mean())


def binary_security_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    attack_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> Dict[str, float]:
    """Compute binary attack recall, normal FPR, R@1% normal FPR, and AUROC using score 1 - p_0(x) (Table III)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(attack_scores, dtype=np.float64)

    is_atk = y_true > 0
    is_nor = y_true == 0
    n_atk = int(is_atk.sum())
    n_nor = int(is_nor.sum())

    pred_atk = y_pred > 0
    recall = (100.0 * float((pred_atk & is_atk).sum()) / n_atk) if n_atk > 0 else 0.0
    fpr = (100.0 * float((pred_atk & is_nor).sum()) / n_nor) if n_nor > 0 else 0.0

    if n_atk == 0 or n_nor == 0:
        return {
            "attack_recall": recall,
            "normal_fpr": fpr,
            "recall_at_1pct_fpr": 0.0,
            "auroc": 0.0,
        }

    nor_scores = np.sort(scores[is_nor])
    atk_scores = scores[is_atk]
    max_fp = int(np.floor(target_fpr * n_nor))
    if max_fp <= 0:
        thresh = float(nor_scores[-1]) + 1e-12
    elif max_fp >= n_nor:
        thresh = float(nor_scores[0]) - 1e-12
    else:
        thresh = float(nor_scores[n_nor - max_fp])
    r_at_1 = 100.0 * float((atk_scores > thresh).mean())

    # Exact rank-based AUROC handling ties via average ranks
    all_scores = np.concatenate([nor_scores, atk_scores], axis=0)
    order = np.argsort(all_scores, kind="mergesort")
    sorted_s = all_scores[order]
    ranks = np.empty(len(all_scores), dtype=np.float64)
    i = 0
    n_all = len(all_scores)
    while i < n_all:
        j = i + 1
        while j < n_all and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_ranks = ranks[n_nor:]
    auc = (float(pos_ranks.sum()) - 0.5 * n_atk * (n_atk + 1)) / (float(n_atk) * float(n_nor))

    return {
        "attack_recall": float(recall),
        "normal_fpr": float(fpr),
        "recall_at_1pct_fpr": float(r_at_1),
        "auroc": float(100.0 * np.clip(auc, 0.0, 1.0)),
    }


def rolling_window_macro_f1(round_cms: Dict[int, np.ndarray], window: int = 8) -> List[tuple[int, float]]:
    """Compute trailing `window`-round Macro-F1 over present classes (Fig. 4 and Fig. 8b)."""
    rounds = sorted(round_cms.keys())
    curve = []
    for r in rounds:
        w_cm = np.zeros((6, 6), dtype=np.int64)
        for k in range(max(rounds[0], r - window + 1), r + 1):
            if k in round_cms:
                w_cm += round_cms[k]
        curve.append((r, macro_f1_from_cm(w_cm, present_only=True) / 100.0))
    return curve


def cumulative_macro_f1(round_cms: Dict[int, np.ndarray]) -> List[tuple[int, float]]:
    """Compute cumulative stream Macro-F1 across rounds (Fig. 5)."""
    acc = np.zeros((6, 6), dtype=np.int64)
    out = []
    for r in sorted(round_cms.keys()):
        acc = acc + round_cms[r]
        out.append((r, macro_f1_from_cm(acc, present_only=True) / 100.0))
    return out


def rounds_to_targets(
    round_cms: Dict[int, np.ndarray],
    onset_round: int = 21,
    targets_pct: Sequence[float] = (70.0, 75.0, 80.0),
    window: int = 4,
) -> Dict[int, Optional[int]]:
    """Rounds elapsed after `onset_round` until rolling `window`-round Macro-F1 reaches each target (Fig. 8b)."""
    results: Dict[int, Optional[int]] = {int(t): None for t in targets_pct}
    max_r = max(round_cms.keys()) if round_cms else onset_round
    for r in range(onset_round + window - 1, max_r + 1):
        w_cm = np.zeros((6, 6), dtype=np.int64)
        for k in range(r - window + 1, r + 1):
            if k in round_cms:
                w_cm += round_cms[k]
        score = macro_f1_from_cm(w_cm, present_only=True)
        elapsed = r - onset_round + 1
        for t in targets_pct:
            ti = int(t)
            if results[ti] is None and score >= float(t):
                results[ti] = int(elapsed)
    return results


@dataclass
class TeacherDiagnosticsTracker:
    """Track the four teacher diagnostics reported in Fig. 6 (Section VI-C4)."""
    round_nlls: List[float] = field(default_factory=list)
    total_nll_sum: float = 0.0
    total_events: int = 0
    attack_queries: int = 0
    attack_confused: int = 0
    normal_queries: int = 0
    normal_fp: int = 0

    def update_round(self, event_probs: np.ndarray, event_labels: np.ndarray) -> None:
        if len(event_labels) == 0:
            return
        idx = np.arange(len(event_labels))
        nlls = -np.log(np.clip(event_probs[idx, event_labels], 1e-12, 1.0))
        self.round_nlls.append(float(np.mean(nlls)))
        self.total_nll_sum += float(np.sum(nlls))
        self.total_events += int(len(event_labels))

        preds = event_probs.argmax(axis=1)
        atk_mask = event_labels > 0
        if np.any(atk_mask):
            self.attack_queries += int(atk_mask.sum())
            confused = (preds[atk_mask] > 0) & (preds[atk_mask] != event_labels[atk_mask])
            self.attack_confused += int(confused.sum())

        nor_mask = event_labels == 0
        if np.any(nor_mask):
            self.normal_queries += int(nor_mask.sum())
            self.normal_fp += int((preds[nor_mask] > 0).sum())

    def summary(self) -> Dict[str, float]:
        mean_nll = self.total_nll_sum / max(1, self.total_events)
        nll_sd = float(np.std(self.round_nlls)) if len(self.round_nlls) > 1 else 0.0
        atk_conf = 100.0 * self.attack_confused / max(1, self.attack_queries)
        nor_fpr = 100.0 * self.normal_fp / max(1, self.normal_queries)
        return {
            "teacher_nll": float(mean_nll),
            "across_round_nll_sd": float(nll_sd),
            "attack_confusion_pct": float(atk_conf),
            "normal_fpr_pct": float(nor_fpr),
        }
