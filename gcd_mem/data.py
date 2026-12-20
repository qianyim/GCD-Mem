"""Hierarchical ADS-B stream dataset loader (Sections III-A and VI-A1).

Loads sharded ADS-B surveillance streams organized by regional edge server:
  - Hierarchical topology: M regional edge servers, N ADS-B ground stations
  - Trajectory-disjoint local splits per station and round:
      0 -> training set D_i^t
      1 -> feedback set D_{i,fb}^t (with 48-h rolling feedback pool for sparse incidents)
      2 -> test set
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLASS_NAMES = ("normal", "position", "altitude", "velocity", "replay", "flooding")
SETTINGS = ("non_iid_only", "drift_only", "non_iid_drift")
SPLIT_TRAIN = 0
SPLIT_FEEDBACK = 1
SPLIT_TEST = 2


@dataclass
class WindowSplit:
    """Batch of 16-frame kinematic windows with operational event identifiers."""
    X: np.ndarray                         # (N, 16, 27) float32
    y: np.ndarray                         # (N,) int64 in {0..5}
    event_id: np.ndarray                  # (N,) int64
    mode_id: Optional[np.ndarray] = None  # (N,) int64 optional recurring mode label (-1 if N/A)

    def __len__(self) -> int:
        return int(len(self.y))

    @property
    def empty(self) -> bool:
        return len(self.y) == 0


def empty_split() -> WindowSplit:
    return WindowSplit(
        X=np.empty((0, 16, 27), dtype=np.float32),
        y=np.empty(0, dtype=np.int64),
        event_id=np.empty(0, dtype=np.int64),
        mode_id=np.empty(0, dtype=np.int64),
    )


def concat_splits(parts: Sequence[WindowSplit]) -> WindowSplit:
    non_empty = [p for p in parts if not p.empty]
    if not non_empty:
        return empty_split()
    modes = [
        p.mode_id if p.mode_id is not None else np.full(len(p), -1, dtype=np.int64)
        for p in non_empty
    ]
    return WindowSplit(
        X=np.concatenate([p.X for p in non_empty], axis=0),
        y=np.concatenate([p.y for p in non_empty], axis=0),
        event_id=np.concatenate([p.event_id for p in non_empty], axis=0),
        mode_id=np.concatenate(modes, axis=0),
    )


def distinct_event_counts(split: WindowSplit, num_classes: int = 6) -> np.ndarray:
    """Count distinct labeled events E_{i,y}^t per class y in {0..5}."""
    if split.empty:
        return np.zeros(num_classes, dtype=np.int64)
    pairs = np.stack((split.event_id, split.y), axis=1)
    unique_pairs = np.unique(pairs, axis=0)
    return np.bincount(unique_pairs[:, 1], minlength=num_classes)


def representative_event_windows(split: WindowSplit) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group labeled training or feedback windows by distinct (event_id, label) operational events."""
    if split.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pairs = np.stack((split.event_id, split.y), axis=1)
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return unique_pairs[:, 0], unique_pairs[:, 1], inverse


class ADSBFederatedStream:
    """Stream reader over sharded regional ADS-B benchmark directories."""

    def __init__(
        self,
        dataset_dir: str | Path,
        setting: str = "non_iid_drift",
        num_modes: int = 3,
        edges_subset: Optional[Sequence[str]] = None,
    ):
        base = Path(dataset_dir)
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting!r}; expected one of {SETTINGS}")
        if num_modes not in (3, 5, 10):
            raise ValueError("num_modes must be one of {3, 5, 10}")
        self.setting = setting
        self.num_modes = int(num_modes)

        # Resolve regime-specific directory (e.g., data/ADSBiq/non_iid_drift) or direct dataset directory
        candidates = [
            base / f"{setting}_m{num_modes}",
            base / setting,
            base,
        ]
        self.root = next((p for p in candidates if (p / "edges.json").is_file()), base)

        meta_path = self.root / "metadata.json"
        edges_path = self.root / "edges.json"
        if not edges_path.is_file():
            raise FileNotFoundError(
                f"Dataset shards not found under {base}. See data/README.md for the expected shard layout."
            )

        self.metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        all_edges: Dict[str, List[str]] = json.loads(edges_path.read_text())["edges"]
        if edges_subset is not None:
            keep = set(edges_subset)
            self.edges = {eid: list(members) for eid, members in sorted(all_edges.items()) if eid in keep}
        else:
            self.edges = {eid: list(members) for eid, members in sorted(all_edges.items())}

        self.clients: List[str] = [cid for members in self.edges.values() for cid in members]
        self.client_to_edge: Dict[str, str] = {
            cid: eid for eid, members in self.edges.items() for cid in members
        }
        self.num_rounds: int = int(self.metadata.get("num_rounds", 120))
        self.warmup_rounds: int = int(self.metadata.get("warmup_rounds", 4))

        self._shards: Dict[str, Dict[str, np.ndarray]] = {}
        for eid in self.edges:
            shard_file = self.root / "shards" / f"{eid}.npz"
            if not shard_file.is_file():
                raise FileNotFoundError(f"Missing edge shard {shard_file}")
            with np.load(shard_file) as z:
                self._shards[eid] = {k: z[k] for k in z.files}

        self._index: Dict[Tuple[str, int, int], np.ndarray] = {}
        for eid, arrays in self._shards.items():
            st = arrays["station_idx"].astype(np.int64)
            rd = arrays["round_id"].astype(np.int64)
            keys = st * 256 + rd
            order = np.argsort(keys, kind="stable")
            sorted_keys = keys[order]
            uniq, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
            for uk, s0, cnt in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
                si, b = divmod(int(uk), 256)
                self._index[(eid, si, b)] = order[s0 : s0 + cnt]

    def get_round_splits(self, cid: str, round_id: int) -> Tuple[WindowSplit, WindowSplit, WindowSplit]:
        """Return trajectory-disjoint (D_i^t, round-t feedback, round-t test) splits for station `cid`."""
        eid = self.client_to_edge[cid]
        si = self.edges[eid].index(cid)
        idx = self._index.get((eid, si, int(round_id)))
        if idx is None or len(idx) == 0:
            return empty_split(), empty_split(), empty_split()

        shard = self._shards[eid]
        X = shard["X"][idx].astype(np.float32)
        y = shard["y"][idx].astype(np.int64)
        ev = shard["event_id"][idx].astype(np.int64)
        sp = shard["split"][idx]
        if "mode_id" in shard:
            modes = shard["mode_id"][idx].astype(np.int64)
        else:
            modes = np.full(len(y), -1, dtype=np.int64)

        def sub(role_code: int) -> WindowSplit:
            m = sp == role_code
            if not np.any(m):
                return empty_split()
            return WindowSplit(X=X[m], y=y[m], event_id=ev[m], mode_id=modes[m])

        return sub(SPLIT_TRAIN), sub(SPLIT_FEEDBACK), sub(SPLIT_TEST)

    def get_round_training_and_feedback(
        self,
        cid: str,
        round_id: int,
        feedback_window_rounds: int = 8,
    ) -> Tuple[WindowSplit, WindowSplit]:
        """Return round-t training set D_i^t and 48-h (8 six-hour rounds) rolling feedback pool D_{i,fb}^t."""
        tr_cur, _, _ = self.get_round_splits(cid, round_id)
        start_r = max(self.warmup_rounds, round_id - int(feedback_window_rounds) + 1)
        fbs = [self.get_round_splits(cid, r)[1] for r in range(start_r, round_id + 1)]
        return tr_cur, concat_splits(fbs)
