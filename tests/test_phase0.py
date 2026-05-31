# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Phase 0 tests — grid_sample, box_ops, position_encoding, variant_configs.

Run with: ``source .venv-mlx/bin/activate && pytest rfdetr_mlx/tests/test_phase0.py -v``
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed — skipping parity tests")
import torch.nn.functional as F  # noqa: N812

from rfdetr_mlx.utils.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from rfdetr_mlx.utils.grid_sample import bilinear_grid_sample
from rfdetr_mlx.utils.position_encoding import gen_sineembed_for_position
from rfdetr_mlx.variant_configs import VARIANT_CONFIGS, VariantConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_torch(arr: mx.array) -> torch.Tensor:
    return torch.from_numpy(np.array(arr))


def _to_mlx(t: torch.Tensor) -> mx.array:
    return mx.array(t.numpy())


def _assert_close(
    actual: mx.array,
    expected: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    msg: str = "",
) -> None:
    """Assert that *actual* (MLX) is close to *expected* (PyTorch)."""
    actual_np = np.array(actual)
    expected_np = expected.numpy()
    np.testing.assert_allclose(actual_np, expected_np, rtol=rtol, atol=atol, err_msg=msg)


# ---------------------------------------------------------------------------
# 1. grid_sample
# ---------------------------------------------------------------------------

GRID_SAMPLE_CASES = [
    # (padding_mode, align_corners)
    pytest.param("zeros", False, id="zeros_no_align"),
    pytest.param("zeros", True, id="zeros_align"),
    pytest.param("border", False, id="border_no_align"),
    pytest.param("border", True, id="border_align"),
]


@pytest.mark.parametrize("padding_mode,align_corners", GRID_SAMPLE_CASES)
def test_grid_sample_identity(padding_mode: str, align_corners: bool) -> None:
    """Sampling at the pixel centres should return the identity (no change)."""
    batch, ch, h, w = 2, 3, 8, 10
    input_t = torch.randn(batch, ch, h, w)

    # Build grid that maps to exactly the pixel centres
    xs = torch.linspace(-1, 1, w)
    ys = torch.linspace(-1, 1, h)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    grid_t = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)

    expected = F.grid_sample(input_t, grid_t, mode="bilinear", padding_mode=padding_mode, align_corners=align_corners)

    actual = bilinear_grid_sample(
        _to_mlx(input_t),
        _to_mlx(grid_t),
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    _assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_grid_sample_random() -> None:
    """Random grid with zeros padding — match PyTorch."""
    batch, ch, h, w = 1, 4, 6, 8
    out_h, out_w = 4, 5

    input_t = torch.randn(batch, ch, h, w)
    grid_t = torch.rand(batch, out_h, out_w, 2) * 3 - 1.5  # mix of inside/outside

    expected = F.grid_sample(input_t, grid_t, mode="bilinear", padding_mode="zeros", align_corners=False)
    actual = bilinear_grid_sample(_to_mlx(input_t), _to_mlx(grid_t), padding_mode="zeros", align_corners=False)

    _assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_grid_sample_border_random() -> None:
    """Random grid with border padding — match PyTorch."""
    batch, ch, h, w = 2, 2, 5, 5
    out_h, out_w = 3, 3

    input_t = torch.randn(batch, ch, h, w)
    grid_t = torch.rand(batch, out_h, out_w, 2) * 3 - 1.5

    expected = F.grid_sample(input_t, grid_t, mode="bilinear", padding_mode="border", align_corners=False)
    actual = bilinear_grid_sample(_to_mlx(input_t), _to_mlx(grid_t), padding_mode="border", align_corners=False)

    _assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_grid_sample_raises_unsupported_padding() -> None:
    with pytest.raises(ValueError, match="Unsupported padding_mode"):
        bilinear_grid_sample(
            mx.ones((1, 1, 4, 4)),
            mx.zeros((1, 2, 2, 2)),
            padding_mode="reflection",
        )


def test_grid_sample_raises_valid() -> None:
    """All valid modes do not raise."""
    inp = mx.zeros((1, 2, 4, 4))
    grid = mx.zeros((1, 2, 2, 2))
    bilinear_grid_sample(inp, grid, padding_mode="zeros")
    bilinear_grid_sample(inp, grid, padding_mode="border")


# ---------------------------------------------------------------------------
# 2. box_ops
# ---------------------------------------------------------------------------


def test_box_cxcywh_to_xyxy_1d() -> None:
    t_cxcywh = torch.tensor([[0.5, 0.5, 0.2, 0.3]])
    expected = torch.tensor([[0.4, 0.35, 0.6, 0.65]])

    actual = box_cxcywh_to_xyxy(_to_mlx(t_cxcywh))
    _assert_close(actual, expected)


def test_box_xyxy_to_cxcywh_1d() -> None:
    t_xyxy = torch.tensor([[0.4, 0.35, 0.6, 0.65]])
    expected = torch.tensor([[0.5, 0.5, 0.2, 0.3]])

    actual = box_xyxy_to_cxcywh(_to_mlx(t_xyxy))
    _assert_close(actual, expected)


def test_box_round_trip() -> None:
    """cxcywh → xyxy → cxcywh is identity (within tolerance)."""
    t = torch.rand(5, 4)
    round_trip = box_xyxy_to_cxcywh(box_cxcywh_to_xyxy(_to_mlx(t)))
    _assert_close(round_trip, t)


def test_box_clips_negative_wh() -> None:
    """Negative width/height should be clamped to 0."""
    t_bad = torch.tensor([[0.5, 0.5, -0.1, 0.3]])
    result = box_cxcywh_to_xyxy(_to_mlx(t_bad))
    w = np.array(result[0, 2] - result[0, 0])
    assert w == 0.0, "Negative width not clamped to zero"


def test_box_batched() -> None:
    t = torch.rand(3, 100, 4)
    actual = box_cxcywh_to_xyxy(_to_mlx(t))
    # Check batch dimension preserved and values match per-slice computation
    expected = torch.cat([_to_torch(box_cxcywh_to_xyxy(_to_mlx(t[i]))) for i in range(3)]).reshape(3, 100, 4)
    _assert_close(actual, expected)


# ---------------------------------------------------------------------------
# 3. position_encoding
# ---------------------------------------------------------------------------

# Reference PyTorch implementation (copied from rfdetr models/transformer.py)
_REF_GEN_SINEEMBED = None


def _ref_gen_sineembed(pos_tensor: torch.Tensor, dim: int = 128) -> torch.Tensor:
    """Exact reference from rfdetr.models.transformer.gen_sineembed_for_position."""
    scale = 2 * math.pi
    dim_t = torch.arange(dim, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / dim)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)
        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError(f"Unknown pos_tensor shape(-1):{pos_tensor.size(-1)}")
    return pos


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_sineembed_2d(dim: int) -> None:
    """2D positions — match reference exactly."""
    nq, bs = 5, 2
    pos = torch.rand(nq, bs, 2)

    expected = _ref_gen_sineembed(pos, dim=dim)
    actual = gen_sineembed_for_position(_to_mlx(pos), dim=dim)

    _assert_close(actual, expected)


@pytest.mark.parametrize("dim", [64, 128])
def test_sineembed_4d(dim: int) -> None:
    """4D positions (with width/height) — match reference."""
    nq, bs = 3, 1
    pos = torch.rand(nq, bs, 4)
    pos[:, :, 2:] = pos[:, :, 2:] * 0.5 + 0.1  # ensure w/h are in a reasonable range

    expected = _ref_gen_sineembed(pos, dim=dim)
    actual = gen_sineembed_for_position(_to_mlx(pos), dim=dim)

    _assert_close(actual, expected)


def test_sineembed_different_dims() -> None:
    """Output dim matches: 2D input → 2*dim, 4D input → 4*dim."""
    pos2d = mx.random.uniform(shape=(3, 2, 2))
    pos4d = mx.random.uniform(shape=(3, 2, 4))

    out2d = gen_sineembed_for_position(pos2d, dim=128)
    out4d = gen_sineembed_for_position(pos4d, dim=128)

    assert out2d.shape == (3, 2, 256)
    assert out4d.shape == (3, 2, 512)


def test_sineembed_raises_unknown_dim() -> None:
    with pytest.raises(ValueError, match="Unknown pos_tensor"):
        gen_sineembed_for_position(mx.zeros((3, 2, 3)), dim=128)


def test_sineembed_export_shape() -> None:
    """Export path uses (batch, nq, pos_dim) shape."""
    batch_shape = (2, 5, 2)  # (bs, nq, 2) — export path
    pos = mx.random.uniform(shape=batch_shape)
    out = gen_sineembed_for_position(pos, dim=128)
    assert out.shape == (2, 5, 256)

    # Compare against PyTorch reference with same shape
    expected = _ref_gen_sineembed(torch.from_numpy(np.array(pos)), dim=128)
    _assert_close(out, expected)


# ---------------------------------------------------------------------------
# 4. variant_configs
# ---------------------------------------------------------------------------


def test_all_variants_registered() -> None:
    expected_names = {
        "rf-detr-nano",
        "rf-detr-small",
        "rf-detr-medium",
        "rf-detr-large",
        "rf-detr-base",
        "rf-detr-seg-nano",
        "rf-detr-seg-small",
        "rf-detr-seg-medium",
        "rf-detr-seg-large",
        "rf-detr-seg-xlarge",
        "rf-detr-seg-2xlarge",
        "rf-detr-seg-preview",
    }
    assert set(VARIANT_CONFIGS.keys()) == expected_names
    assert len(VARIANT_CONFIGS) == 12


@pytest.mark.parametrize(
    "name",
    [
        "rf-detr-nano",
        "rf-detr-small",
        "rf-detr-medium",
        "rf-detr-large",
        "rf-detr-base",
        "rf-detr-seg-nano",
        "rf-detr-seg-small",
        "rf-detr-seg-medium",
        "rf-detr-seg-large",
        "rf-detr-seg-xlarge",
        "rf-detr-seg-2xlarge",
        "rf-detr-seg-preview",
    ],
)
def test_each_variant_lookup(name: str) -> None:
    cfg = VariantConfig.get(name)
    assert cfg.variant_name == name
    assert isinstance(cfg.resolution, int) and cfg.resolution > 0
    assert isinstance(cfg.dec_layers, int) and cfg.dec_layers > 0
    assert isinstance(cfg.num_queries, int) and cfg.num_queries > 0
    assert cfg.hidden_dim in {256, 384}


def test_variant_config_immutable() -> None:
    cfg = VariantConfig.get("rf-detr-nano")
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        cfg.resolution = 999  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        cfg.variant_name = "hacked"  # type: ignore[misc]


def test_variant_config_unknown_raises() -> None:
    with pytest.raises(KeyError, match="Unknown variant"):
        VariantConfig.get("rf-detr-nonexistent")


def test_seg_variants_have_seg_head() -> None:
    seg_variants = [v for v in VARIANT_CONFIGS.values() if v.segmentation_head]
    assert len(seg_variants) == 7
    for v in seg_variants:
        assert v.mask_downsample_ratio > 0


def test_resolution_divisible_by_patch_windows() -> None:
    """Resolution must be divisible by patch_size * num_windows."""
    for cfg in VARIANT_CONFIGS.values():
        block = cfg.patch_size * cfg.num_windows
        assert cfg.resolution % block == 0, (
            f"{cfg.variant_name}: resolution={cfg.resolution} not divisible by "
            f"patch_size={cfg.patch_size} * num_windows={cfg.num_windows} = {block}"
        )


def test_pe_matches_or_override() -> None:
    """Positional encoding size matches resolution // patch_size, or is explicitly overridden."""
    for cfg in VARIANT_CONFIGS.values():
        derived = cfg.resolution // cfg.patch_size
        assert cfg.positional_encoding_size == derived or cfg.variant_name == "rf-detr-base", (
            f"{cfg.variant_name}: PE={cfg.positional_encoding_size}, "
            f"expected derived={derived}"
        )
