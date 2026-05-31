# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Multi-Scale Deformable Attention for MLX.

Reference: ``rfdetr.models.ops.modules.ms_deform_attn`` (PyTorch).
"""

from __future__ import annotations

import math
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn

from rfdetr_mlx.utils.grid_sample import bilinear_grid_sample


def ms_deform_attn_core_mlx(
    value: mx.array,
    spatial_shapes: Sequence[tuple[int, int]],
    sampling_locations: mx.array,
    attention_weights: mx.array,
) -> mx.array:
    """Multi-scale deformable attention core — per-level bilinear sampling.

    Args:
        value: ``(B, n_heads, head_dim, Σ(H*W))`` — flattened value tensor.
        spatial_shapes: List of ``(H, W)`` pairs, one per feature level.
        sampling_locations: ``(B, Lq, n_heads, n_levels, n_points, 2)`` —
            normalised sampling coordinates in ``[0, 1]``.
        attention_weights: ``(B, Lq, n_heads, n_levels * n_points)``.

    Returns:
        ``(B, Lq, n_heads * head_dim)`` — attended output.
    """
    B, n_heads, head_dim, _ = value.shape
    _, Lq, _, n_levels, n_points, _ = sampling_locations.shape

    # Convert sampling locations from [0, 1] → [-1, 1] for grid_sample
    sampling_grids = 2 * sampling_locations - 1  # (B, Lq, n_heads, n_levels, n_points, 2)

    # Split value by level: cumulative offsets
    offset = 0
    sampling_value_list: list[mx.array] = []

    for level_idx, (height, width) in enumerate(spatial_shapes):
        area = height * width

        # Extract value for this level: (B, n_heads, head_dim, area)
        value_l = value[..., offset : offset + area]

        # Reshape to spatial: (B, n_heads, head_dim, H, W) → (B*n_heads, head_dim, H, W)
        value_l = mx.reshape(value_l, (B, n_heads, head_dim, height, width))
        value_l = mx.reshape(value_l, (B * n_heads, head_dim, height, width))

        # Extract grid for this level: (B, Lq, n_heads, n_points, 2)
        #   sampling_grids: (B, Lq, n_heads, n_levels, n_points, 2)
        #   → select level: (B, Lq, n_heads, n_points, 2)
        #   → transpose to (B, n_heads, Lq, n_points, 2)
        #   → flatten to (B*n_heads, Lq, n_points, 2)
        grid_l = sampling_grids[..., level_idx, :, :]  # (B, Lq, n_heads, n_points, 2)
        grid_l = mx.transpose(grid_l, (0, 2, 1, 3, 4))  # (B, n_heads, Lq, n_points, 2)
        grid_l = mx.reshape(grid_l, (B * n_heads, Lq, n_points, 2))

        # Bilinear sample: (B*n_heads, head_dim, Lq, n_points)
        sampled = bilinear_grid_sample(
            value_l, grid_l, padding_mode="zeros", align_corners=False
        )
        sampling_value_list.append(sampled)

        offset += area

    # Stack level results: (B*n_heads, head_dim, Lq, n_levels, n_points)
    # → flatten to (B*n_heads, head_dim, Lq, n_levels * n_points)
    stacked = mx.stack(sampling_value_list, axis=-2)  # stack along new dim before last
    stacked = mx.reshape(
        stacked, (B * n_heads, head_dim, Lq, n_levels * n_points)
    )

    # Reshape attention_weights: (B, Lq, n_heads, n_levels * n_points)
    # → (B, n_heads, Lq, n_levels * n_points) → (B*n_heads, 1, Lq, n_levels * n_points)
    attn = mx.transpose(attention_weights, (0, 2, 1, 3))  # (B, n_heads, Lq, NP)
    attn = mx.reshape(attn, (B * n_heads, 1, Lq, n_levels * n_points))

    # Weighted sum: (B*n_heads, head_dim, Lq, N*P) * (B*n_heads, 1, Lq, N*P)
    # → sum over N*P → (B*n_heads, head_dim, Lq)
    output = (stacked * attn).sum(axis=-1)

    # Reshape: (B*n_heads, head_dim, Lq) → (B, n_heads*head_dim, Lq) → (B, Lq, n_heads*head_dim)
    output = mx.reshape(output, (B, n_heads * head_dim, Lq))
    output = mx.transpose(output, (0, 2, 1))
    return output


# ---------------------------------------------------------------------------
# MSDeformAttn module
# ---------------------------------------------------------------------------


class MSDeformAttn(nn.Module):
    """Multi-Scale Deformable Attention module.

    Args:
        d_model: Hidden dimension.
        n_levels: Number of feature pyramid levels.
        n_heads: Number of attention heads.
        n_points: Number of sampling points per head per level.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_levels: int = 4,
        n_heads: int = 8,
        n_points: int = 4,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model must be divisible by n_heads, got {d_model} and {n_heads}"
            )

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(
            d_model, n_heads * n_levels * n_points * 2
        )
        self.attention_weights = nn.Linear(
            d_model, n_heads * n_levels * n_points
        )
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize with the same scheme as the PyTorch reference."""
        # sampling_offsets weight → zero
        self.sampling_offsets.weight = mx.zeros_like(self.sampling_offsets.weight)
        # sampling_offsets bias → star-shaped grid
        thetas = (
            mx.arange(self.n_heads, dtype=mx.float32) * (2.0 * math.pi / self.n_heads)
        )
        grid_init = mx.stack([mx.cos(thetas), mx.sin(thetas)], axis=-1)
        grid_init = grid_init / mx.abs(grid_init).max(axis=-1, keepdims=True)
        grid_init = mx.reshape(grid_init, (self.n_heads, 1, 1, 2))
        grid_init = mx.repeat(grid_init, self.n_levels, axis=1)
        grid_init = mx.repeat(grid_init, self.n_points, axis=2)
        for i in range(self.n_points):
            grid_init = grid_init.at[:, :, i, :].multiply(i + 1)
        self.sampling_offsets.bias = mx.reshape(grid_init, (-1,))

        # attention_weights → zero
        self.attention_weights.weight = mx.zeros_like(self.attention_weights.weight)
        self.attention_weights.bias = mx.zeros_like(self.attention_weights.bias)

        # value_proj → Xavier uniform
        self.value_proj.weight = _xavier_uniform(self.value_proj.weight)
        self.value_proj.bias = mx.zeros_like(self.value_proj.bias)

        # output_proj → Xavier uniform
        self.output_proj.weight = _xavier_uniform(self.output_proj.weight)
        self.output_proj.bias = mx.zeros_like(self.output_proj.bias)

    def __call__(
        self,
        query: mx.array,
        reference_points: mx.array,
        input_flatten: mx.array,
        input_spatial_shapes: mx.array,
        input_level_start_index: mx.array,
        input_padding_mask: mx.array | None = None,
        spatial_shapes_hw: Sequence[tuple[int, int]] | None = None,
    ) -> mx.array:
        """Forward pass.

        Args:
            query: ``(B, Lq, d_model)``.
            reference_points: ``(B, Lq, n_levels, 2)`` or ``(B, Lq, n_levels, 4)``
                in ``[0, 1]`` normalised coordinates.
            input_flatten: ``(B, Σ(H*W), d_model)`` — flattened multi-scale features.
            input_spatial_shapes: ``(n_levels, 2)`` — ``[(H_0, W_0), ...]``.
            input_level_start_index: ``(n_levels,)`` — cumulative offsets.
            input_padding_mask: Optional ``(B, Σ(H*W))`` bool mask.
            spatial_shapes_hw: Optional Python ``(H, W)`` pairs (used when
                ``input_spatial_shapes`` is a tensor whose values are hard to
                extract for splitting). When provided, these are used for
                splitting ``value`` by level.

        Returns:
            ``(B, Lq, d_model)``.
        """
        B, Lq, _ = query.shape
        _, len_input, _ = input_flatten.shape

        # Use Python int pairs when available (safer for splitting)
        shapes: Sequence[tuple[int, int]]
        if spatial_shapes_hw is not None:
            shapes = spatial_shapes_hw
        else:
            shapes = [(int(h), int(w)) for h, w in input_spatial_shapes.tolist()]

        expected_len = sum(h * w for h, w in shapes)
        if expected_len != len_input:
            raise ValueError(
                f"input_spatial_shapes total {expected_len} != flattened length {len_input}"
            )

        # Value projection + padding mask
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            pmask = mx.expand_dims(input_padding_mask, -1)
            value = mx.where(pmask, mx.zeros_like(value), value)

        # Sampling offsets & attention weights from query
        sampling_offsets = self.sampling_offsets(query)
        sampling_offsets = mx.reshape(
            sampling_offsets,
            (B, Lq, self.n_heads, self.n_levels, self.n_points, 2),
        )
        attention_weights = self.attention_weights(query)
        attention_weights = mx.reshape(
            attention_weights,
            (B, Lq, self.n_heads, self.n_levels * self.n_points),
        )

        # Compute sampling locations from reference points + offsets
        if reference_points.shape[-1] == 2:
            # Normalizer: (W, H) per level → (n_levels, 2)
            hw = mx.array([[h, w] for w, h in shapes], dtype=mx.float32)  # (W, H)
            # offset_normalizer: (n_levels, 2)
            # sampling_locations = ref_pts + offsets / normalizer
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets
                / mx.reshape(hw, (1, 1, 1, self.n_levels, 1, 2))
            )
        elif reference_points.shape[-1] == 4:
            # sampling_locations = ref_pts[...,:2] + offsets/n_points * ref_pts[...,2:] * 0.5
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets
                / self.n_points
                * reference_points[:, :, None, :, None, 2:]
                * 0.5
            )
        else:
            raise ValueError(
                f"Last dim of reference_points must be 2 or 4, got {reference_points.shape[-1]}"
            )

        # Softmax over attention weights
        attention_weights = mx.softmax(attention_weights, axis=-1)

        # Reshape value: (B, ΣHW, d_model) → (B, n_heads, head_dim, ΣHW)
        head_dim = self.d_model // self.n_heads
        value = mx.transpose(value, (0, 2, 1))  # (B, d_model, ΣHW)
        value = mx.reshape(value, (B, self.n_heads, head_dim, len_input))

        # Core deformable attention
        output = ms_deform_attn_core_mlx(
            value=value,
            spatial_shapes=shapes,
            sampling_locations=sampling_locations,
            attention_weights=attention_weights,
        )

        # Output projection
        output = self.output_proj(output)
        return output


def _xavier_uniform(w: mx.array) -> mx.array:
    """Xavier uniform initialization matching PyTorch's ``nn.init.xavier_uniform_``."""
    fan_in = w.shape[-1] if w.ndim >= 1 else 1
    a = math.sqrt(6.0 / fan_in)
    return mx.random.uniform(shape=w.shape, low=-a, high=a)
