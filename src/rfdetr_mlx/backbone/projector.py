# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Multi-Scale Projector with C2f (CSP Bottleneck) for MLX.

Full port of ``rfdetr.models.backbone.projector.MultiScaleProjector``.
"""

from __future__ import annotations

from typing import Sequence

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# ConvNeXt-style LayerNorm (channel-wise, operates on NHWC)
# ---------------------------------------------------------------------------


class ConvNeXtLayerNorm(nn.Module):
    """LayerNorm over the channel dimension for NHWC inputs.

    Equivalent to PyTorch's ``F.layer_norm(x.permute(0,2,3,1), ...).permute(0,3,1,2)``
    — normalises across the last axis (channels) of a NHWC tensor.
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((normalized_shape,))
        self.bias = mx.zeros((normalized_shape,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return (x - mean) * mx.rsqrt(var + self.eps) * self.weight + self.bias


# ---------------------------------------------------------------------------
# ConvX — Conv2d + Norm + Activation
# ---------------------------------------------------------------------------


class ConvX(nn.Module):
    """Conv2d → Norm → Activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        act: str = "relu",
        layer_norm: bool = False,
        rms_norm: bool = False,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=(stride, stride),
            padding=padding,
            groups=groups,
        )
        if rms_norm:
            self.norm = nn.RMSNorm(out_channels)
        elif layer_norm:
            self.norm = ConvNeXtLayerNorm(out_channels)
        else:
            self.norm = None

        if act == "silu":
            self.act = nn.SiLU()
        elif act == "relu":
            self.act = nn.ReLU()
        elif act is None:
            self.act = None
        else:
            raise ValueError(f"Unsupported activation: {act}")

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


# ---------------------------------------------------------------------------
# Bottleneck — two ConvX with optional residual
# ---------------------------------------------------------------------------


class Bottleneck(nn.Module):
    """Two ConvX blocks with residual connection."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        groups: int = 1,
        kernel_size: int = 3,
        act: str = "silu",
        layer_norm: bool = False,
        rms_norm: bool = False,
    ):
        super().__init__()
        self.cv1 = ConvX(c1, c2, kernel_size, act=act, layer_norm=layer_norm, rms_norm=rms_norm)
        self.cv2 = ConvX(c2, c2, kernel_size, groups=groups, act=act, layer_norm=layer_norm, rms_norm=rms_norm)
        self.add = shortcut and c1 == c2

    def __call__(self, x: mx.array) -> mx.array:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


# ---------------------------------------------------------------------------
# C2f — CSP Bottleneck with 2 convolutions
# ---------------------------------------------------------------------------


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions.

    Args:
        c1: Input channels.
        c2: Output channels.
        n: Number of bottleneck blocks.
        shortcut: Bottleneck residual.
        groups: Conv groups.
        e: Expansion ratio for hidden channels.
        act: Activation function.
        layer_norm: Use ConvNeXtLayerNorm.
        rms_norm: Use RMSNorm.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        groups: int = 1,
        e: float = 0.5,
        act: str = "silu",
        layer_norm: bool = False,
        rms_norm: bool = False,
    ):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = ConvX(c1, 2 * self.c, 1, act=act, layer_norm=layer_norm, rms_norm=rms_norm)
        self.cv2 = ConvX(
            (2 + n) * self.c, c2, 1, act=act, layer_norm=layer_norm, rms_norm=rms_norm,
        )
        self.m = [
            Bottleneck(
                self.c, self.c, shortcut, groups,
                kernel_size=3, act=act, layer_norm=layer_norm, rms_norm=rms_norm,
            )
            for _ in range(n)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, H, W, c1) NHWC
        y = self.cv1(x)  # (B, H, W, 2*c)
        y1, y2 = mx.split(y, 2, axis=-1)  # two halves of c channels each
        parts = [y1, y2]  # type: list[mx.array]
        part = y2
        for m in self.m:
            part = m(part)
            parts.append(part)
        fused = mx.concatenate(parts, axis=-1)  # (B, H, W, (2+n)*c)
        return self.cv2(fused)


# ---------------------------------------------------------------------------
# MultiScaleProjector
# ---------------------------------------------------------------------------


class MultiScaleProjector(nn.Module):
    """Multi-scale feature projector with C2f fusion.

    Port of ``rfdetr.models.backbone.projector.MultiScaleProjector``.
    For P4 (scale=1.0): concatenates multi-scale features → C2f → LayerNorm.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        scale_factors: Sequence[float] | None = None,
        num_blocks: int = 3,
        layer_norm: bool = True,
        rms_norm: bool = False,
    ):
        super().__init__()
        if scale_factors is None:
            scale_factors = [1.0]
        self.scale_factors = scale_factors

        # Build stages as integer-indexable lists (for weight loading compatibility)
        self.c2f_list: list[C2f] = []
        self.ln_list: list[nn.Module | None] = []

        for scale in scale_factors:
            if scale == 1.0:
                in_dim = sum(in_channels)
                c2f = C2f(
                    in_dim, out_channels, n=num_blocks,
                    layer_norm=layer_norm, rms_norm=rms_norm,
                )
                ln = ConvNeXtLayerNorm(out_channels) if layer_norm else None
                self.c2f_list.append(c2f)
                self.ln_list.append(ln)
            else:
                raise NotImplementedError(
                    f"scale_factor={scale} not yet supported in MLX port"
                )

    def __call__(self, x: list[mx.array]) -> list[mx.array]:
        """Fuse multi-scale backbone features."""
        results = []
        for idx in range(len(self.c2f_list)):
            c2f = self.c2f_list[idx]
            ln = self.ln_list[idx]
            fused = mx.concatenate(x, axis=1)
            fused = mx.transpose(fused, (0, 2, 3, 1))
            fused = c2f(fused)
            if ln is not None:
                fused = ln(fused)
            fused = mx.transpose(fused, (0, 3, 1, 2))
            results.append(fused)
        return results
