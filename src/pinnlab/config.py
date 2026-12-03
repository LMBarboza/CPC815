"""Experiment configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Config:
    """All hyperparameters of one experiment; ``num_epochs`` counts Adam steps, ``batch_size`` is N_r."""
    k: float = 1.0

    arch: str = "mlp"
    num_layers: int = 4
    layer_size: int = 32
    activation: str = "tanh"
    num_fourier_features: int = 64
    fourier_scale: float = 1.0

    learning_rate: float = 1e-3
    lr_decay_steps: int = 5000
    lr_decay_rate: float = 0.98
    batch_size: int = 256
    num_epochs: int = 20000

    bc_weight: float = 20.0
    normalize_residual: bool = True

    k_init: float = 1.5
    num_measurements: int = 0
    noise_level: float = 0.0
    data_weight: float = 20.0

    seed: int = 42
    log_every: int = 100
    eval_resolution: int = 201

    def with_(self, **changes) -> "Config":
        """Copy with some fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)

    def diff(self, other: "Config" | None = None) -> dict:
        """Fields that differ from ``other`` (default ``Config()``)."""
        other = other or Config()
        return {f.name: getattr(self, f.name) for f in fields(self)
                if getattr(self, f.name) != getattr(other, f.name)}
