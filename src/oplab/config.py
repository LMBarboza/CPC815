"""Dataset and experiment configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace


@dataclass(frozen=True)
class DataSpec:
    """One generated dataset: problem, input-field type, correlation lengths (in grid points) and split."""

    problem: str = "elasticity"
    field: str = "binary"
    length_scale_x: float = 6.0
    length_scale_y: float = 6.0
    nx: int = 32
    n_train: int = 1000
    n_test: int = 200
    e_lo: float = 0.3
    e_hi: float = 8.0
    e_std: float = 0.5
    t_final: float = 1.0
    seed: int = 0

    @property
    def n_samples(self) -> int:
        return self.n_train + self.n_test

    @property
    def channels(self) -> int:
        return 2 if self.problem == "burgers" else 1

    @property
    def label(self) -> str:
        """Short human-readable name, e.g. ``binary 6x3`` or ``burgers 12x3``."""
        kind = self.field if self.problem == "elasticity" else "burgers"
        return f"{kind} {self.length_scale_x:g}x{self.length_scale_y:g}"

    @property
    def name(self) -> str:
        """File stem that identifies the dataset uniquely."""
        parts = [self.problem]
        if self.problem == "elasticity":
            parts.append(self.field)
            parts.append(f"e{self.e_lo:g}-{self.e_hi:g}" if self.field == "binary" else f"s{self.e_std:g}")
        else:
            parts.append(f"t{self.t_final:g}")
        parts += [f"lx{self.length_scale_x:g}", f"ly{self.length_scale_y:g}", f"n{self.nx}",
                  f"N{self.n_samples}", f"seed{self.seed}"]
        return "_".join(parts)

    def with_(self, **changes) -> "DataSpec":
        return replace(self, **changes)


@dataclass(frozen=True)
class Config:
    """All hyperparameters of one experiment; ``num_epochs`` counts Adam steps, ``batch_size`` counts functions."""

    data: DataSpec = field(default_factory=DataSpec)
    model: str = "fno"

    width: int = 32
    modes: int = 12
    pad_frac: float = 0.125
    num_layers: int = 4
    projection_size: int = 128
    coord_features: bool = True
    fno_activation: str = "gelu"

    branch: str = "mlp"
    n_sensors: int = 16
    latent_dim: int = 64
    branch_layers: int = 4
    branch_size: int = 128
    cnn_widths: tuple[int, ...] = (16, 32, 64)
    trunk_layers: int = 4
    trunk_size: int = 128
    trunk_harmonics: int = 0
    don_activation: str = "tanh"
    batch_points: int = 256

    learning_rate: float = 1e-3
    lr_decay_steps: int = 1000
    lr_decay_rate: float = 0.9
    batch_size: int = 20
    num_epochs: int = 5000

    seed: int = 0
    log_every: int = 100

    def with_(self, **changes) -> "Config":
        """Copy with some fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> dict:
        """Flat dictionary; dataset fields get a ``data.`` prefix and the dataset label is added."""
        d = asdict(self)
        data = d.pop("data")
        d["dataset"] = self.data.label
        d.update({f"data.{k}": v for k, v in data.items()})
        d["cnn_widths"] = list(self.cnn_widths)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Inverse of ``to_dict``; unknown keys (metrics) are ignored."""
        names = {f.name for f in fields(cls)} - {"data"}
        data = DataSpec(**{k[5:]: v for k, v in d.items() if k.startswith("data.")})
        kwargs = {k: v for k, v in d.items() if k in names}
        if "cnn_widths" in kwargs:
            kwargs["cnn_widths"] = tuple(kwargs["cnn_widths"])
        return cls(data=data, **kwargs)

    def diff(self, other: "Config" | None = None) -> dict:
        """Fields that differ from ``other`` (default ``Config()``)."""
        other = other or Config()
        return {f.name: getattr(self, f.name) for f in fields(self)
                if getattr(self, f.name) != getattr(other, f.name)}


CORRELATION_LENGTHS = [(3.0, 3.0), (6.0, 6.0), (12.0, 12.0), (12.0, 3.0)]
BURGERS_CORRELATION_LENGTHS = [(3.0, 3.0), (6.0, 6.0), (12.0, 3.0)]


def study_datasets() -> dict[str, list[DataSpec]]:
    """The datasets of the study, grouped as ``binary``, ``lognormal`` and ``burgers``."""
    groups = {f: [DataSpec(problem="elasticity", field=f, length_scale_x=a, length_scale_y=b)
                  for a, b in CORRELATION_LENGTHS] for f in ("binary", "lognormal")}
    groups["burgers"] = [DataSpec(problem="burgers", length_scale_x=a, length_scale_y=b)
                         for a, b in BURGERS_CORRELATION_LENGTHS]
    return groups
