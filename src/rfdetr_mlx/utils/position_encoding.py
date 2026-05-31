# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Sinusoidal position encoding for transformer query positions.

Replicates ``rfdetr.models.transformer.gen_sineembed_for_position`` in MLX.
"""

from __future__ import annotations

import math

import mlx.core as mx


def gen_sineembed_for_position(pos_tensor: mx.array, dim: int = 128) -> mx.array:
    """Generate sinusoidal position embeddings from normalised coordinates.

    Args:
        pos_tensor: Tensor of shape ``(num_queries, batch_size, pos_dim)`` where
            ``pos_dim`` is either 2 (``[cx, cy]``) or 4 (``[cx, cy, w, h]``),
            or shape ``(batch_size, num_queries, pos_dim)`` when called from
            the export (inference) path.
        dim: Output embedding dimension per coordinate axis.

    Returns:
        Tensor of shape ``(num_queries, batch_size, dim_out)`` where
        ``dim_out = 2 * dim`` for 2D positions or ``4 * dim`` for 4D positions.
    """
    scale = 2 * math.pi

    # Temperature-based frequency bands
    dim_t = mx.arange(dim, dtype=pos_tensor.dtype)
    dim_t = 10000 ** (2 * (dim_t // 2) / dim)

    x_embed = pos_tensor[..., 0] * scale  # [n_q, bs] or [bs, n_q]
    y_embed = pos_tensor[..., 1] * scale

    # [n_q, bs, 1] / [dim] → [n_q, bs, dim]
    pos_x = x_embed[..., None] / dim_t
    pos_y = y_embed[..., None] / dim_t

    # Interleave sin(even) and cos(odd): result[i] = sin(pos[2*i]), cos(pos[2*i+1])
    # PyTorch equivalent: torch.stack((sin(even), cos(odd)), dim=3).flatten(2)
    def _interleave_sin_cos(t: mx.array) -> mx.array:
        sin_even = mx.sin(t[..., 0::2])  # [..., nq, bs, dim/2]
        cos_odd = mx.cos(t[..., 1::2])
        # Stack and reshape to interleave: [..., nq, bs, dim/2, 2] -> [..., nq, bs, dim]
        interleaved = mx.stack([sin_even, cos_odd], axis=-1)
        return mx.reshape(interleaved, (*interleaved.shape[:-2], -1))

    pos_x = _interleave_sin_cos(pos_x)
    pos_y = _interleave_sin_cos(pos_y)

    if pos_tensor.shape[-1] == 2:
        pos = mx.concatenate([pos_y, pos_x], axis=-1)
    elif pos_tensor.shape[-1] == 4:
        w_embed = pos_tensor[..., 2] * scale
        pos_w = w_embed[..., None] / dim_t
        pos_w = _interleave_sin_cos(pos_w)

        h_embed = pos_tensor[..., 3] * scale
        pos_h = h_embed[..., None] / dim_t
        pos_h = _interleave_sin_cos(pos_h)

        pos = mx.concatenate([pos_y, pos_x, pos_w, pos_h], axis=-1)
    else:
        raise ValueError(f"Unknown pos_tensor shape(-1): {pos_tensor.shape[-1]}")

    return pos
