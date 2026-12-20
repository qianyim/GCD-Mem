"""GCD-Mem: Graph-Coordinated Discriminative Memory for Federated ADS-B Attack Detection."""

from .models import Detector, build_encoder, BACKBONE_SPECS
from .memory import PairedMemoryEntry, PairedMemoryBank
from .gnn import EdgeKnowledgeGNN
from .trainer import ABLATION_VARIANTS, GCDMemConfig, GCDMemFederatedTrainer

__all__ = [
    "Detector",
    "build_encoder",
    "BACKBONE_SPECS",
    "PairedMemoryEntry",
    "PairedMemoryBank",
    "EdgeKnowledgeGNN",
    "ABLATION_VARIANTS",
    "GCDMemConfig",
    "GCDMemFederatedTrainer",
]
