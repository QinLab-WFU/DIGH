from dataclasses import dataclass


@dataclass
class Config:
    bits: int = 32
    visual_dim: int = 512
    semantic_dim: int = 512
    outer_epochs: int = 100
    vae_passes: int = 3
    hash_passes: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    synthetic_per_class: int = 5000
    contrastive_weight: float = 0.1
    reconstruction_weight: float = 1.0
    temperature: float = 0.07
