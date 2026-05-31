# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Bounding-box coordinate conversion utilities for MLX.

Functions match ``rfdetr.utilities.box_ops`` semantics exactly.
"""

from __future__ import annotations

import mlx.core as mx


def box_cxcywh_to_xyxy(x: mx.array) -> mx.array:
    """Convert boxes from ``(cx, cy, w, h)`` to ``(x0, y0, x1, y1)`` format.

    Args:
        x: Tensor of shape ``(..., 4)`` with ``[center_x, center_y, width, height]``.

    Returns:
        Tensor of shape ``(..., 4)`` with ``[x0, y0, x1, y1]``.
    """
    x_c, y_c, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    w = mx.clip(w, 0.0, None)
    h = mx.clip(h, 0.0, None)
    x0 = x_c - 0.5 * w
    y0 = y_c - 0.5 * h
    x1 = x_c + 0.5 * w
    y1 = y_c + 0.5 * h
    return mx.stack([x0, y0, x1, y1], axis=-1)


def box_xyxy_to_cxcywh(x: mx.array) -> mx.array:
    """Convert boxes from ``(x0, y0, x1, y1)`` to ``(cx, cy, w, h)`` format.

    Args:
        x: Tensor of shape ``(..., 4)`` with ``[x0, y0, x1, y1]``.

    Returns:
        Tensor of shape ``(..., 4)`` with ``[center_x, center_y, width, height]``.
    """
    x0, y0, x1, y1 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    w = x1 - x0
    h = y1 - y0
    return mx.stack([cx, cy, w, h], axis=-1)
