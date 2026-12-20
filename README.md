# Beyond Attack Similarity: Graph-Coordinated Discriminative Memory for Federated ADS-B Attack Detection Under Distribution Shifts

Official PyTorch implementation of **GCD-Mem**.

## Overview

In federated Automatic Dependent Surveillance–Broadcast (ADS-B) attack detection, variations in normal traffic across ground stations and over time can limit the transferability of historical knowledge, even when attacks are similar. **GCD-Mem** operates over a hierarchical station–edge–cloud architecture without sharing raw data:

1. **Cross-Temporal Paired Discriminative Memory (`gcd_mem/memory.py`)**: In a frozen reference space $f_{\mathrm{ref}}$, each station pairs observed attack prototypes with concurrent normal-traffic prototypes. Regional edge servers maintain bounded $n$-slot memory banks via event-weighted **Merge**, **Insert**, and diversity-aware **Replace** updates.
2. **Graph-Coordinated Knowledge Selection (`gcd_mem/gnn.py`)**: A shared three-layer edge GNN $\boldsymbol{\psi}_b$ models temporal evolution, compatibility with local normal traffic across stations, and inter-class dependencies to select transferable historical knowledge for each station.
3. **Personalized Distillation and Feedback (`gcd_mem/distillation.py`)**: Each station combines selected historical knowledge with its local Anchor detector to form a personalized teacher, returns $(d+1)$ feedback derivatives per queried class to update the edge GNN, and distills the teacher into its local detector.

## Repository Structure

```text
GCD-Mem/
├── gcd_mem/
│   ├── models.py          # Sequence encoders (LSTM, 1D-CNN, Transformer), heads, & shared warm-up
│   ├── data.py            # Sharded ADS-B stream loader for hierarchical 204-station deployments
│   ├── memory.py          # Paired discriminative memory (Merge / Insert / Replace)
│   ├── gnn.py             # Three-layer edge GNN (Temporal, Spatial, and Class domains)
│   ├── distillation.py    # Personalized teacher, exact feedback derivatives, & distillation
│   ├── trainer.py         # Hierarchical training workflow (Algorithm 1) & all 7 ablation variants
│   └── metrics.py         # Macro-F1, per-class F1, recall/FPR/R@1%/AUROC, & teacher diagnostics
├── scripts/
│   ├── run_main.py        # Main GCD-Mem evaluation across backbones and regimes (Section VI-B)
│   ├── run_ablation.py    # Component & progressive GNN-layer ablation study (Section VI-C)
│   └── run_capacity.py    # Memory capacity evaluation across 3, 5, and 10 recurring modes (Section VI-D)
└── data/
    └── README.md          # Data sources and expected shard tensor schema
```

## Installation

Python $\ge 3.10$ and PyTorch $\ge 2.1$ are recommended:

```bash
pip install -r requirements.txt
```

## Running Experiments

Prepare dataset shards under `data/<Dataset>/<setting>/` following `data/README.md`, then run:

### 1. Detection Under Non-IID Data and Drift (Section VI-B)

```bash
python scripts/run_main.py \
  --dataset ADSBiq \
  --setting non_iid_drift \
  --backbone lstm \
  --seeds 42 43 44 45 46 \
  --output outputs/main_adsbiq_gcdmem.json
```

### 2. Ablation Study (Section VI-C)

Evaluates `full` alongside all seven ablation variants (`two_stage`, `one_stage`, `fixed_weights`, `attack_only_memory`, `shuffled_pairing`, `unfiltered_kd`, and `without_memory`):

```bash
python scripts/run_ablation.py \
  --dataset ADSBiq \
  --seeds 42 43 44 45 46 \
  --output outputs/ablation_adsbiq.json
```

### 3. Memory Capacity at the First Recurrence (Section VI-D)

```bash
python scripts/run_capacity.py \
  --dataset ADSBiq \
  --setting drift_only \
  --modes 5 \
  --slots 2 3 4 5 \
  --split heldout \
  --seeds 42 43 44 45 46
```

## License

This project is released under the [MIT License](LICENSE).
