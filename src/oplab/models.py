"""Neural operators: the Fourier Neural Operator and DeepONet with an MLP or a CNN branch."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import jax.numpy as jnp
from flax import linen as nn
from jax import random
from jax.tree_util import tree_leaves

from pinnlab.models import DenseLayer, get_activation


class SpectralConv2d(nn.Module):
    """Multiplies the lowest ``modes1 x modes2`` Fourier modes of each channel by learned complex weights.

    Two weight blocks hold the positive and the negative frequencies of the first axis; ``rfft2`` makes the second
    axis non-negative, so together they cover every retained mode.
    """

    features: int
    modes1: int
    modes2: int

    @nn.compact
    def __call__(self, x):
        H, W, in_features = x.shape
        scale = 1.0 / (in_features * self.features)
        init = lambda key, shape: scale * random.uniform(key, shape)
        shape = (self.modes1, self.modes2, in_features, self.features)
        w_pos = self.param("w_pos_real", init, shape) + 1j * self.param("w_pos_imag", init, shape)
        w_neg = self.param("w_neg_real", init, shape) + 1j * self.param("w_neg_imag", init, shape)

        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        x_ft = jnp.fft.rfft2(x, axes=(0, 1))
        out_ft = jnp.zeros((H, W // 2 + 1, self.features), dtype=x_ft.dtype)
        out_ft = out_ft.at[:m1, :m2].set(jnp.einsum("xyi,xyio->xyo", x_ft[:m1, :m2], w_pos[:m1, :m2]))
        out_ft = out_ft.at[-m1:, :m2].set(jnp.einsum("xyi,xyio->xyo", x_ft[-m1:, :m2], w_neg[:m1, :m2]))
        return jnp.fft.irfft2(out_ft, s=(H, W), axes=(0, 1))


class FNO2d(nn.Module):
    """Fourier Neural Operator mapping a field ``(H, W, C_in)`` to a field ``(H, W, out_channels)``.

    Lifting, ``num_layers`` Fourier layers ``v <- sigma(W v + K v)`` on a zero-padded grid, and a two-layer projection.
    With ``coord_features`` the grid coordinates are appended to the input channels.
    """

    out_channels: int = 1
    width: int = 32
    modes1: int = 12
    modes2: int = 12
    num_layers: int = 4
    pad_frac: float = 0.125
    projection_size: int = 128
    coord_features: bool = True
    activation: str = "gelu"

    @nn.compact
    def __call__(self, q, coords):
        act = get_activation(self.activation)
        H, W = q.shape[:2]
        v = jnp.concatenate([q, coords], axis=-1) if self.coord_features else q
        v = DenseLayer(self.width)(v)

        pad = int(round(self.pad_frac * H))
        if pad > 0:
            v = jnp.pad(v, ((pad, pad), (pad, pad), (0, 0)))
        for layer in range(self.num_layers):
            v = SpectralConv2d(self.width, self.modes1, self.modes2)(v) + DenseLayer(self.width)(v)
            if layer < self.num_layers - 1:
                v = act(v)
        if pad > 0:
            v = v[pad:-pad, pad:-pad]

        v = act(DenseLayer(self.projection_size)(v))
        return DenseLayer(self.out_channels)(v)


class MlpBranch(nn.Module):
    """Branch net on the flattened sensor values."""

    latent: int
    num_layers: int = 4
    layer_size: int = 128
    activation: str = "tanh"

    @nn.compact
    def __call__(self, q):
        act = get_activation(self.activation)
        b = q.reshape(-1)
        for _ in range(self.num_layers):
            b = act(DenseLayer(self.layer_size)(b))
        return DenseLayer(self.latent)(b)


class CnnBranch(nn.Module):
    """2D CNN encoder: convolution, ReLU and 2x2 average pooling per width, then flatten and a dense layer."""

    latent: int
    widths: Sequence[int] = (16, 32, 64)

    @nn.compact
    def __call__(self, q):
        for width in self.widths:
            q = nn.relu(nn.Conv(features=width, kernel_size=(3, 3), padding="SAME")(q))
            if min(q.shape[:2]) >= 2:
                q = nn.avg_pool(q, window_shape=(2, 2), strides=(2, 2))
        return nn.Dense(self.latent)(q.reshape(-1))


def periodic_features(xy, harmonics: int):
    """``cos(pi k x), sin(pi k x), cos(pi k y), sin(pi k y)`` for ``k = 1..harmonics``: exactly 2-periodic in each axis."""
    k = jnp.pi * jnp.arange(1, harmonics + 1, dtype=xy.dtype)
    angles = (xy[..., :, None] * k).reshape(*xy.shape[:-1], -1)
    return jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=-1)


class Trunk(nn.Module):
    """Trunk net: ``(x, y) -> p`` basis functions, with the activation applied to the output as well.

    With ``harmonics > 0`` the coordinates are first expanded into periodic Fourier features, so every basis function
    is periodic on ``[-1, 1)^2``.
    """

    latent: int
    num_layers: int = 4
    layer_size: int = 128
    activation: str = "tanh"
    harmonics: int = 0

    @nn.compact
    def __call__(self, xy):
        act = get_activation(self.activation)
        t = periodic_features(xy, self.harmonics) if self.harmonics > 0 else xy
        for _ in range(self.num_layers):
            t = act(DenseLayer(self.layer_size)(t))
        return act(DenseLayer(self.latent)(t))


class DeepONet(nn.Module):
    """``G(q)(x, y)_c = sum_k b_{c,k}(q) t_k(x, y) + b0_c``.

    The branch sees the input field on the sensor grid ``(n, n, C_in)`` and outputs ``latent * out_channels``
    coefficients; the trunk is shared by the output channels. Points ``xy`` have shape ``(P, 2)`` and lie in [-1, 1]^2.
    """

    branch: nn.Module
    trunk: nn.Module
    latent: int
    out_channels: int = 1

    @nn.compact
    def __call__(self, q, xy):
        b = self.branch(q).reshape(self.out_channels, self.latent)
        t = self.trunk(xy)
        bias = self.param("bias", nn.initializers.zeros, (self.out_channels,))
        return t @ b.T + bias


def build_model(cfg, out_channels: int) -> nn.Module:
    """Build the operator described by ``cfg``."""
    if cfg.model == "fno":
        return FNO2d(out_channels=out_channels, width=cfg.width, modes1=cfg.modes, modes2=cfg.modes,
                     num_layers=cfg.num_layers, pad_frac=cfg.pad_frac, projection_size=cfg.projection_size,
                     coord_features=cfg.coord_features, activation=cfg.fno_activation)
    if cfg.model == "deeponet":
        branch_out = cfg.latent_dim * out_channels
        if cfg.branch == "mlp":
            branch = MlpBranch(branch_out, cfg.branch_layers, cfg.branch_size, cfg.don_activation)
        elif cfg.branch == "cnn":
            branch = CnnBranch(branch_out, tuple(cfg.cnn_widths))
        else:
            raise ValueError(f"Unknown branch {cfg.branch!r}; choose 'mlp' or 'cnn'")
        trunk = Trunk(cfg.latent_dim, cfg.trunk_layers, cfg.trunk_size, cfg.don_activation, cfg.trunk_harmonics)
        return DeepONet(branch=branch, trunk=trunk, latent=cfg.latent_dim, out_channels=out_channels)
    raise ValueError(f"Unknown model {cfg.model!r}; choose 'fno' or 'deeponet'")


def count_params(params) -> int:
    """Number of real parameters; works on arrays and on the shapes returned by ``jax.eval_shape``."""
    return int(sum(math.prod(p.shape) for p in tree_leaves(params)))
