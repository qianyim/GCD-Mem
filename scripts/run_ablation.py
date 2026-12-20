#!/usr/bin/env python3
"""Run ablation study under Non-IID + Drift (Section VI-C, Tables IV-V & Figs. 5-6)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gcd_mem.data import ADSBFederatedStream, CLASS_NAMES
from gcd_mem.trainer import ABLATION_VARIANTS, GCDMemConfig, GCDMemFederatedTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("ADSBiq", "Pirolley"), default="ADSBiq")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--variants", nargs="+", choices=ABLATION_VARIANTS, default=list(ABLATION_VARIANTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--backbone", default="lstm")
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stream = ADSBFederatedStream(args.data_root / args.dataset, setting="non_iid_drift", num_modes=3)
    results = {}

    for variant in args.variants:
        seed_runs = []
        for seed in args.seeds:
            cfg = GCDMemConfig(
                backbone=args.backbone,
                variant=variant,
                seed=seed,
                max_rounds=args.max_rounds,
                device=args.device,
            )
            res = GCDMemFederatedTrainer(stream, cfg).run()
            seed_runs.append(res)
            print(
                f"[{args.dataset} | variant={variant} | seed={seed}] "
                f"Macro-F1={res['macro_f1']:.2f}%, FPR={res['normal_fpr']:.2f}%"
            )

        f1s = [r["macro_f1"] for r in seed_runs]
        per_cls = np.mean([r["per_class_f1"] for r in seed_runs], axis=0)
        results[variant] = {
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_sd": float(np.std(f1s)),
            "normal_fpr_mean": float(np.mean([r["normal_fpr"] for r in seed_runs])),
            "attack_recall_mean": float(np.mean([r["attack_recall"] for r in seed_runs])),
            "per_class_f1_mean": {CLASS_NAMES[i]: float(per_cls[i]) for i in range(6)},
            "runs": seed_runs,
        }

    if "full" in results:
        full_f1 = results["full"]["macro_f1_mean"]
        for variant, info in results.items():
            info["delta_vs_full"] = float(info["macro_f1_mean"] - full_f1)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"Saved ablation summary to {args.output}")


if __name__ == "__main__":
    main()
