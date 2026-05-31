# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Bilinear grid sampling for MLX — gather-based implementation.

Drop-in replacement for ``torch.nn.functional.grid_sample(..., mode='bilinear')``
that works natively on the Metal backend without requiring a fused GPU kernel.

Reference: ``rfdetr.utilities.tensors._bilinear_grid_sample`` (MPS-compatible path).
"""

from __future__ import annotations

import mlx.core as mx


def bilinear_grid_sample(
    input_: mx.array,
    grid: mx.array,
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> mx.array:
    """Bilinear grid sampling for MLX.

    Args:
        input_: Feature map of shape ``(N, C, H_in, W_in)``.
        grid: Sampling grid of shape ``(N, H_out, W_out, 2)`` with values in
            ``[-1, 1]``, where ``(grid[..., 0], grid[..., 1])`` are the ``(x, y)``
            coordinates (width, height).
        padding_mode: ``"zeros"`` returns 0 for out-of-bounds samples;
            ``"border"`` clamps to the nearest border pixel.
        align_corners: If ``True``, ``grid`` extremes ``±1`` map to the centre
            of the corner pixels at positions ``(0, 0)`` and ``(W-1, H-1)``.

    Returns:
        Sampled tensor of shape ``(N, C, H_out, W_out)``.
    """
    if padding_mode not in ("zeros", "border"):
        msg = (
            f"Unsupported padding_mode={padding_mode!r} for manual grid sampling. "
            "Only 'zeros' and 'border' are supported."
        )
        raise ValueError(msg)

    batch_size, channels, height, width = input_.shape
    grid_h = grid.shape[1]
    grid_w = grid.shape[2]

    # Unnormalize [-1, 1] → floating-point pixel coordinates
    if align_corners:
        ix = (grid[..., 0] + 1) * (width - 1) / 2  # [N, H_out, W_out]
        iy = (grid[..., 1] + 1) * (height - 1) / 2
    else:
        ix = (grid[..., 0] + 1) * width / 2 - 0.5
        iy = (grid[..., 1] + 1) * height / 2 - 0.5

    ix0 = mx.floor(ix).astype(mx.int32)
    iy0 = mx.floor(iy).astype(mx.int32)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    # Bilinear weights: fractional distance from top-left corner  [N, 1, H_out, W_out]
    wx1 = mx.expand_dims(ix - ix0.astype(input_.dtype), 1)
    wy1 = mx.expand_dims(iy - iy0.astype(input_.dtype), 1)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    # Clamp coordinates
    w_clamp = width - 1
    h_clamp = height - 1

    if padding_mode == "border":
        ix0 = mx.clip(ix0, 0, w_clamp)
        iy0 = mx.clip(iy0, 0, h_clamp)
        ix1 = mx.clip(ix1, 0, w_clamp)
        iy1 = mx.clip(iy1, 0, h_clamp)
    else:
        # Zeros mode: record which corners fall inside the image
        in_x0 = (ix0 >= 0) & (ix0 < width)
        in_x1 = (ix1 >= 0) & (ix1 < width)
        in_y0 = (iy0 >= 0) & (iy0 < height)
        in_y1 = (iy1 >= 0) & (iy1 < height)

        ix0 = mx.clip(ix0, 0, w_clamp)
        iy0 = mx.clip(iy0, 0, h_clamp)
        ix1 = mx.clip(ix1, 0, w_clamp)
        iy1 = mx.clip(iy1, 0, h_clamp)

    flat = mx.reshape(input_, (batch_size, channels, height * width))

    def _gather(iy_idx: mx.array, ix_idx: mx.array) -> mx.array:
        idx = (iy_idx * width + ix_idx).reshape(batch_size, -1)
        idx = mx.expand_dims(idx, 1)
        idx = mx.broadcast_to(idx, (batch_size, channels, idx.shape[-1]))
        gathered = mx.take_along_axis(flat, idx, axis=2)
        return mx.reshape(gathered, (batch_size, channels, grid_h, grid_w))

    v00 = _gather(iy0, ix0)
    v10 = _gather(iy0, ix1)
    v01 = _gather(iy1, ix0)
    v11 = _gather(iy1, ix1)

    if padding_mode == "zeros":
        invalid = mx.zeros((batch_size, 1, grid_h, grid_w), dtype=input_.dtype)
        one = mx.ones_like(invalid)
        mask00 = (in_x0 & in_y0).astype(input_.dtype).reshape(batch_size, 1, grid_h, grid_w)
        mask10 = (in_x1 & in_y0).astype(input_.dtype).reshape(batch_size, 1, grid_h, grid_w)
        mask01 = (in_x0 & in_y1).astype(input_.dtype).reshape(batch_size, 1, grid_h, grid_w)
        mask11 = (in_x1 & in_y1).astype(input_.dtype).reshape(batch_size, 1, grid_h, grid_w)
        v00 = v00 * mask00
        v10 = v10 * mask10
        v01 = v01 * mask01
        v11 = v11 * mask11

    return wx0 * wy0 * v00 + wx1 * wy0 * v10 + wx0 * wy1 * v01 + wx1 * wy1 * v11
