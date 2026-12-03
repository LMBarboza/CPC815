"""Network architectures and the factory that builds them."""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn


CUSTOM_ACTIVATIONS: dict[str, Callable] = {}


def register_activation(name: str):
    """Register a custom activation under ``name``."""

    def decorator(fn: Callable) -> Callable:
        CUSTOM_ACTIVATIONS[name] = fn
        return fn

    return decorator


def get_activation(name: str) -> Callable:
    if name in CUSTOM_ACTIVATIONS:
        return CUSTOM_ACTIVATIONS[name]
    for namespace in (jax.nn, jnp):
        fn = getattr(namespace, name, None)
        if callable(fn):
            return fn
    raise ValueError(f"Unknown activation {name!r}. Register it with @register_activation.")


class DenseLayer(nn.Module):
    """Dense layer y = x W + b."""

    features: int
    kernel_init: Callable = nn.initializers.glorot_normal()
    bias_init: Callable = nn.initializers.zeros

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", self.kernel_init, (x.shape[-1], self.features))
        bias = self.param("bias", self.bias_init, (self.features,))
        return jnp.dot(x, kernel) + bias


def normalize(inputs, lower, upper):
    """Map each input coordinate to [-1, 1]."""
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)
    return 2.0 * (jnp.stack(inputs) - lower) / (upper - lower) - 1.0


class Mlp(nn.Module):
    """Multilayer perceptron."""

    num_layers: int = 4
    layer_size: int = 32
    activation: str = "tanh"
    lower: Sequence[float] = (-1.0, -1.0)
    upper: Sequence[float] = (1.0, 1.0)

    def hidden(self, x):
        act = get_activation(self.activation)
        for _ in range(self.num_layers):
            x = act(DenseLayer(self.layer_size)(x))
        return x

    @nn.compact
    def __call__(self, *inputs):
        x = normalize(inputs, self.lower, self.upper)
        x = self.hidden(x)
        return DenseLayer(1)(x)[0]


class FourierMlp(Mlp):
    """MLP preceded by fixed random Fourier features [cos(2 pi B x), sin(2 pi B x)]."""

    num_fourier_features: int = 64
    fourier_scale: float = 1.0

    @nn.compact
    def __call__(self, *inputs):
        x = normalize(inputs, self.lower, self.upper)
        B = self.param(
            "fourier_B",
            nn.initializers.normal(stddev=self.fourier_scale),
            (x.shape[-1], self.num_fourier_features),
        )
        proj = 2.0 * jnp.pi * jnp.dot(x, jax.lax.stop_gradient(B))
        x = jnp.concatenate([jnp.cos(proj), jnp.sin(proj)])
        x = self.hidden(x)
        return DenseLayer(1)(x)[0]


ARCHITECTURES: dict[str, type[nn.Module]] = {
    "mlp": Mlp,
    "fourier_mlp": FourierMlp,
}


def build_model(config, domain) -> nn.Module:
    """Build the network described by ``config``."""
    try:
        cls = ARCHITECTURES[config.arch]
    except KeyError as err:
        raise ValueError(f"Unknown arch {config.arch!r}; choose from {list(ARCHITECTURES)}") from err

    kwargs = dict(
        num_layers=config.num_layers,
        layer_size=config.layer_size,
        activation=config.activation,
        lower=tuple(domain.lower),
        upper=tuple(domain.upper),
    )
    if cls is FourierMlp:
        kwargs.update(
            num_fourier_features=config.num_fourier_features,
            fourier_scale=config.fourier_scale,
        )
    return cls(**kwargs)
